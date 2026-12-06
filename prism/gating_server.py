"""Serve one frozen PRISM gate workspace on a trusted loopback connection."""

import base64
import hashlib
from functools import lru_cache
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from io import BytesIO, TextIOWrapper
import json
from pathlib import Path
from shutil import copyfileobj
from tempfile import TemporaryFile
from threading import BoundedSemaphore
from urllib.parse import urlsplit
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np
from PIL import Image

from .gating import GateWorkspace, MAX_GATE_BYTES, implementation_fingerprint, manifest


def selection_image(workspace, evidence, rows):
    """Rasterize all selected spots in the exact domain of the displayed layer."""
    width, height = workspace.meta["width_px"], workspace.meta["height_px"]
    canvas = np.zeros((height, width), dtype=np.uint8)
    canvas.ravel()[workspace.raster_pixels[rows[evidence[rows] != 0]]] = 1
    indexed = Image.fromarray(canvas)
    indexed.putpalette([0, 0, 0, 48, 185, 243])
    image = BytesIO()
    indexed.save(image, format="PNG", transparency=0, bits=1, compress_level=1)
    return base64.b64encode(image.getvalue()).decode("ascii")


def create_server(ctx, port, public_origin=None):
    proxy_host = None
    if public_origin:
        url = urlsplit(public_origin)
        if (url.scheme != "https" or not url.hostname or url.username or url.password
                or url.path or url.query or url.fragment):
            raise ValueError("Reverse proxy origin must be an exact HTTPS origin without a path")
        proxy_host = url.netloc
    workspace = GateWorkspace(ctx)
    implementation = implementation_fingerprint()
    bundle = manifest(ctx, workspace.source, workspace.meta, server=True,
                      baseline=workspace.baseline_sha256, layer_score=workspace.score_info)
    figures = ctx.read_dir / "figures"
    static = {
        "/": (Path(__file__).with_name("gate_editor.html").read_bytes(), "text/html; charset=utf-8"),
        "/gate_editor.js": (Path(__file__).with_name("gate_editor.js").read_bytes(),
                            "application/javascript; charset=utf-8"),
        "/manifest.js": (b"", "application/javascript; charset=utf-8"),
        "/manifest.json": (json.dumps(bundle).encode(), "application/json"),
    }
    for names in bundle["layers"].values():
        for name in names:
            static["/" + name] = ((figures / name).read_bytes(), "image/png")
    workspace.ensure_current()
    permits = BoundedSemaphore(2)

    @lru_cache(maxsize=12)
    def layer_density(layer, cuts):
        rows, _ = workspace.layer_rows(layer, cuts)
        width, height = workspace.meta["width_px"], workspace.meta["height_px"]
        density = np.bincount(workspace.raster_pixels[rows], minlength=width * height)
        logged = np.log1p(density.reshape(height, width))
        scale = np.percentile(logged[logged > 0], 98) if logged.any() else 1
        level = np.clip(logged / scale, 0, 1)[..., None]
        dark, light = np.array([12, 16, 23]), np.array([255, 186, 105])
        image = BytesIO()
        Image.fromarray((dark + level * (light - dark)).astype(np.uint8)).save(
            image, format="PNG", compress_level=1)
        return base64.b64encode(image.getvalue()).decode("ascii")

    class Handler(BaseHTTPRequestHandler):
        def setup(self):
            self.request.settimeout(15)
            super().setup()

        def send_headers(self, status, kind, size, *, filename=None):
            self.send_response(status)
            self.send_header("Content-Type", kind)
            self.send_header("Content-Length", str(size))
            self.send_header("Cache-Control", "no-store")
            self.send_header("X-Content-Type-Options", "nosniff")
            self.send_header("Content-Security-Policy", "default-src 'none'; script-src 'self'; "
                             "style-src 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; "
                             "frame-ancestors 'none'; base-uri 'none'; form-action 'none'")
            if filename:
                self.send_header("Content-Disposition", f'attachment; filename="{filename}"')
            self.end_headers()

        def json_response(self, status, data):
            encoded = json.dumps(data).encode()
            self.send_headers(status, "application/json", len(encoded))
            self.wfile.write(encoded)

        def trusted_connection(self):
            origins = {f"http://127.0.0.1:{self.server.server_port}",
                       f"http://localhost:{self.server.server_port}"}
            hosts = {urlsplit(origin).netloc for origin in origins}
            if proxy_host:
                origins.add(public_origin)
                hosts.add(proxy_host)
            origin = self.headers.get("Origin")
            return self.headers.get("Host") in hosts and (not origin or origin in origins)

        def do_GET(self):
            if not self.trusted_connection():
                self.json_response(403, {"error": "Untrusted editor host or origin"})
                return
            asset = static.get(self.path)
            if asset is None:
                self.json_response(404, {"error": "Unknown editor asset"})
                return
            content, kind = asset
            self.send_headers(200, kind, len(content))
            self.wfile.write(content)

        def do_POST(self):
            if self.path not in {"/preview", "/mapping"}:
                self.json_response(404, {"error": "Unknown editor action"})
                return
            if not self.trusted_connection():
                self.json_response(403, {"error": "Cross-origin gate request refused"})
                return
            if self.headers.get_content_type() != "application/json":
                self.json_response(415, {"error": "Expected a JSON gate document"})
                return
            try:
                length = int(self.headers.get("Content-Length", "0"))
            except ValueError:
                length = 0
            if not 0 < length <= MAX_GATE_BYTES:
                self.json_response(413, {"error": "Gate document has invalid size"})
                return
            if not permits.acquire(blocking=False):
                self.json_response(503, {"error": "Editor is busy. Retry in a moment."})
                return
            try:
                content = self.rfile.read(length)
                document = json.loads(content)
                result = workspace.assignments(document, preview=self.path == "/preview")
                evidence, counts, conflicts = result
                if self.path == "/preview":
                    layer = document.get("view_layer")
                    if type(layer) is not int or layer not in workspace.rows:
                        raise ValueError("Unknown preview layer")
                    cuts = workspace.cuts(document)
                    rows, outside = workspace.layer_rows(layer, cuts)
                    self.json_response(200, {
                        "counts": counts, "conflicts": conflicts,
                        "selected": int(np.count_nonzero(evidence[rows])),
                        "visible": len(rows), "outside": outside,
                        "overlay_png": selection_image(workspace, evidence, rows),
                        "density_png": layer_density(layer, cuts) if cuts is not None else None,
                    })
                else:
                    self.download(document, result)
            except (BrokenPipeError, ConnectionResetError, TimeoutError):
                return
            except FileNotFoundError:
                self.json_response(409, {"error": "Run files changed. Reopen the editor."})
            except (ValueError, KeyError, TypeError, UnicodeError) as exc:
                self.json_response(422, {"error": str(exc)})
            finally:
                permits.release()

        def download(self, document, result):
            calls = workspace.mapping(document, result)
            with TemporaryFile() as csv_stream, TemporaryFile() as bundle_stream:
                wrapper = TextIOWrapper(csv_stream, encoding="utf-8", newline="")
                calls.to_csv(wrapper, index=False)
                wrapper.flush()
                wrapper.detach()
                csv_stream.seek(0)
                checksum = hashlib.sha256()
                for binary in iter(lambda: csv_stream.read(1024 * 1024), b""):
                    checksum.update(binary)
                csv_stream.seek(0)
                with ZipFile(bundle_stream, "w", compression=ZIP_DEFLATED, compresslevel=1) as result_zip:
                    with result_zip.open("mapping_manual.csv", "w") as output:
                        copyfileobj(csv_stream, output)
                    gates = json.dumps(document, indent=2)
                    result_zip.writestr("gates.json", gates)
                    result_zip.writestr("receipt.json", json.dumps({
                        "schema": "prism_manual_receipt_v1", "source": workspace.source,
                        "implementation_sha256": implementation,
                        "mode": document.get("mode", "gates_only"),
                        "baseline_mapping_sha256": document.get("baseline_mapping_sha256"),
                        "gates_sha256": hashlib.sha256(gates.encode()).hexdigest(),
                        "mapping_sha256": checksum.hexdigest(), "n_output": len(calls),
                        "gate_counts": result[1],
                    }, indent=2))
                size = bundle_stream.tell()
                bundle_stream.seek(0)
                self.send_headers(200, "application/zip", size, filename="mapping_manual.zip")
                copyfileobj(bundle_stream, self.wfile)

    return ThreadingHTTPServer(("127.0.0.1", port), Handler)


def serve(ctx, port, public_origin=None):
    with create_server(ctx, port, public_origin) as server:
        print(f"Manual editor for {ctx.run_id} at http://127.0.0.1:{server.server_port}/", flush=True)
        try:
            server.serve_forever()
        except KeyboardInterrupt:
            pass
