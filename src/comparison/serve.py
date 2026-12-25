"""Single-policy loopback server. The simulator owns resets, success and gripper conventions."""

import hashlib
import io
import json
import traceback
from http.server import BaseHTTPRequestHandler, HTTPServer

import jax
import numpy as np

from .bundle import check_processor, sha256
from .config import digest, read
from .data.normalization import FieldNormalizer
from .runtime import backend, mesh, restore


def policy(config, assets, checkpoint, protocol):
    import torch

    if config["family"] == "w-wam" and protocol.get("t5_dtype") != "bfloat16":
        raise ValueError("W-WAM evaluation requires bfloat16 T5")
    if config["dataset"] not in protocol["datasets"]:
        raise ValueError("Recipe and benchmark are incompatible")
    train = config["training"]
    if protocol["horizon"] != train["horizon"] or not 0 < protocol["execute"] <= train["horizon"]:
        raise ValueError("Invalid action horizon or execution length")
    metadata = json.loads((checkpoint / "metadata.json").read_text())
    if metadata["config"] != digest(config):
        raise ValueError("Recipe differs from this checkpoint")
    if "params_manifest_sha256" in metadata:
        if sha256(checkpoint / "params" / "manifest.ocdbt") != metadata["params_manifest_sha256"]:
            raise ValueError("Wrong parameter manifest")
    blob = assets.paths["normalization"].read_bytes()
    data = train["data"]
    if hashlib.sha256(blob).hexdigest() != data["stats_sha256"]:
        raise ValueError("Wrong normalization statistics")
    stats = json.loads(blob)
    arch = config["model"]["architecture"]
    if config["family"] == "w-wam":
        from w_wam.inference import infer
        from w_wam.text_encoder import check_source

        if not {"vae", "umt5"}.issubset(assets.paths):
            raise ValueError("Set vae and umt5 in --paths for W-WAM")
        if metadata.get("text_source"):
            check_source(assets.paths["umt5"], metadata["text_source"])
        dims = arch["proprio_dim"], arch["action"]["action_dim"]
    else:
        from q_vla.inference import infer

        if metadata.get("processor_sha256"):
            assets.paths["qwen"] = check_processor(checkpoint, metadata)
        elif "qwen" not in assets.paths:
            raise ValueError("Set qwen in --paths for a locally trained Q-VLA")
        dims = arch["state_dim"], arch["action_dim"]
    state, action = [
        FieldNormalizer(stats[k]["default"], data.get("normalization_mode", "z-score"), d)
        for k, d in zip(("state", "action"), dims)
    ]

    def noise(shape):
        generator = torch.Generator(device="cpu").manual_seed(protocol["noise_seed"])
        return torch.randn(shape, generator=generator, dtype=torch.float32).numpy()

    devices = mesh()
    net = backend(config)
    with jax.set_mesh(devices):
        params = restore(checkpoint / "params", net.shapes, devices)
        predict = infer(net, assets, protocol, noise)

    def execute(canvas, qpos, instruction):
        if qpos.shape != (dims[0],) or not instruction.strip():
            raise ValueError("Invalid state or empty instruction")
        with jax.set_mesh(devices):
            values = predict(params, canvas, state.forward(qpos), instruction)
        chunk = action.backward(np.asarray(values[0], np.float32))
        if chunk.shape != (protocol["horizon"], dims[1]):
            raise ValueError("Invalid action shape")
        return chunk

    return execute, metadata


def serve(config, assets, checkpoint, path, port):
    protocol = read(path)
    fingerprint = hashlib.sha256(path.read_bytes()).hexdigest()
    predict, metadata = policy(config, assets, checkpoint, protocol)

    class Handler(BaseHTTPRequestHandler):
        def reply(self, data):
            body = json.dumps(data, allow_nan=False).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def do_GET(self):
            self.reply(dict(protocol=fingerprint, **metadata))

        def do_POST(self):
            try:
                if self.headers.get("Protocol") != fingerprint:
                    return self.send_error(409, "Protocol mismatch")
                length = int(self.headers["Content-Length"])
                if not 0 < length <= 16 * 1024**2:
                    return self.send_error(413)
                with np.load(io.BytesIO(self.rfile.read(length)), allow_pickle=False) as obs:
                    actions = predict(obs["canvas"], obs["state"], obs["instruction"].item())
                self.reply(actions.tolist())
            except Exception:
                traceback.print_exc()
                self.send_error(500, "Policy failed")

        def log_message(self, *args):
            pass

    with HTTPServer(("127.0.0.1", port), Handler) as server:
        print(f"Ready on 127.0.0.1:{port}, step {metadata['step']}", flush=True)
        server.serve_forever()
