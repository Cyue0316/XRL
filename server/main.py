from __future__ import annotations

import argparse
import json
import mimetypes
import random
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse


try:
    import pyarrow as pa
    import pyarrow.parquet as pq
except ImportError:  # pragma: no cover
    pa = None
    pq = None


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="sae-serve",
        description="Serve SAE reports and lazily preview parquet datasets.",
    )
    parser.add_argument("--host", type=str, default="0.0.0.0", help="Host/interface to bind to.")
    parser.add_argument("--port", type=int, default=8000, help="Port to bind to.")
    parser.add_argument(
        "--reports-root",
        type=str,
        default="sae/report",
        help="Directory containing SAE report HTML files.",
    )
    parser.add_argument(
        "--datasets-root",
        type=str,
        default="datasets",
        help="Directory scanned for parquet files.",
    )
    parser.add_argument(
        "--max-page-size",
        type=int,
        default=200,
        help="Maximum number of rows returned by one API page request.",
    )
    parser.add_argument(
        "--checkpoints-root",
        type=str,
        default="checkpoints",
        help="Root scanned for model.safetensors (playground). If missing, playground APIs return empty/errors.",
    )
    return parser.parse_args()


def _json_safe(value: Any) -> Any:
    if value is None or isinstance(value, (int, float, bool, str)):
        return value
    if isinstance(value, bytes):
        return value.decode("utf-8", errors="replace")
    if isinstance(value, list):
        return [_json_safe(item) for item in value]
    if isinstance(value, dict):
        return {str(k): _json_safe(v) for k, v in value.items()}
    return str(value)


def _read_rows(parquet_file: Any, offset: int, limit: int, columns: list[str] | None) -> list[dict[str, Any]]:
    if limit <= 0:
        return []

    start = max(0, offset)
    to_take = limit
    rows: list[dict[str, Any]] = []
    global_pos = 0
    row_group_count = parquet_file.num_row_groups

    for rg_idx in range(row_group_count):
        rg_meta = parquet_file.metadata.row_group(rg_idx)
        rg_rows = rg_meta.num_rows
        rg_end = global_pos + rg_rows
        if rg_end <= start:
            global_pos = rg_end
            continue
        if to_take <= 0:
            break

        table = parquet_file.read_row_group(rg_idx, columns=columns, use_threads=True)
        local_start = max(0, start - global_pos)
        local_available = rg_rows - local_start
        local_take = min(local_available, to_take)
        if local_take > 0:
            chunk = table.slice(local_start, local_take)
            rows.extend(_json_safe(chunk.to_pylist()))
            to_take -= local_take
        global_pos = rg_end
    return rows


def _list_parquet_files(datasets_root: Path) -> list[str]:
    if not datasets_root.exists():
        return []
    files = sorted(datasets_root.rglob("*.parquet"))
    return [str(path.relative_to(datasets_root)) for path in files]


def _resolve_dataset_file(datasets_root: Path, file_arg: str) -> Path:
    target = (datasets_root / file_arg).resolve()
    root = datasets_root.resolve()
    if root not in target.parents and target != root:
        raise ValueError("Invalid dataset path.")
    if not target.exists() or target.suffix.lower() != ".parquet":
        raise FileNotFoundError(f"Parquet file not found: {file_arg}")
    return target


def _build_handler(
    reports_root: Path,
    datasets_root: Path,
    max_page_size: int,
    checkpoints_root: Path | None,
):
    static_root = Path(__file__).resolve().parent / "static"

    _API_GET_PATHS = frozenset(
        {
            "/api/parquet/files",
            "/api/parquet/schema",
            "/api/parquet/rows",
            "/api/parquet/sample",
            "/api/playground/checkpoints",
            "/api/playground/sae-bundles",
        }
    )
    _API_POST_PATHS = frozenset(
        {
            "/api/playground/generate",
            "/api/playground/feature-heatmap",
            "/api/playground/sae-activations",
        }
    )

    class ServerHandler(BaseHTTPRequestHandler):
        def _send_json(self, payload: dict[str, Any], status: int = 200) -> None:
            body = json.dumps(payload, ensure_ascii=False).encode("utf-8")
            self.send_response(status)
            self.send_header("Content-Type", "application/json; charset=utf-8")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _finish_request_unmatched(self, path: str, method: str) -> None:
            """未知路径：/api/* 始终返回 JSON，避免 BaseHTTPRequestHandler 的 HTML 错误页。"""
            if path.startswith("/api/"):
                if method == "GET" and path in _API_POST_PATHS:
                    self._send_json(
                        {
                            "error": "此路径仅支持 POST。",
                            "path": path,
                            "method": method,
                            "allowed": ["POST"],
                        },
                        status=405,
                    )
                    return
                if method == "POST" and path in _API_GET_PATHS:
                    self._send_json(
                        {
                            "error": "此路径仅支持 GET。",
                            "path": path,
                            "method": method,
                            "allowed": ["GET"],
                        },
                        status=405,
                    )
                    return
                self._send_json(
                    {"error": "未注册的 API 路径。", "path": path, "method": method},
                    status=404,
                )
                return
            self.send_error(HTTPStatus.NOT_FOUND, "Not Found")

        def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:  # noqa: N802
            path = self._normalize_path(self.path)
            if path.startswith("/api/"):
                try:
                    phrase = HTTPStatus(code).phrase
                except ValueError:
                    phrase = "HTTP Error"
                msg = message or phrase
                self._send_json({"error": msg, "path": path, "status": code}, status=code)
                return
            super().send_error(code, message, explain)

        def _send_file(self, path: Path, content_type: str | None = None) -> None:
            if not path.exists() or not path.is_file():
                self.send_error(HTTPStatus.NOT_FOUND, "File not found")
                return
            body = path.read_bytes()
            self.send_response(HTTPStatus.OK)
            guessed = content_type or mimetypes.guess_type(path.name)[0] or "application/octet-stream"
            self.send_header("Content-Type", guessed)
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            try:
                self.wfile.write(body)
            except (BrokenPipeError, ConnectionResetError):
                # Client closed connection early; safe to ignore.
                return

        def _handle_index(self) -> None:
            self._send_file(static_root / "index.html", "text/html; charset=utf-8")

        def _handle_reports(self, rel_path: str) -> None:
            target = (reports_root / rel_path).resolve()
            root = reports_root.resolve()
            if root not in target.parents and target != root:
                self.send_error(HTTPStatus.FORBIDDEN, "Forbidden path")
                return
            if target.is_dir():
                entries = sorted(p.name for p in target.iterdir())
                links = "\n".join(f'<li><a href="/reports/{rel_path}/{name}">{name}</a></li>' for name in entries)
                html = f"<html><body><h3>Reports: /reports/{rel_path}</h3><ul>{links}</ul></body></html>"
                body = html.encode("utf-8")
                self.send_response(HTTPStatus.OK)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
                return
            self._send_file(target)

        def _handle_static(self, rel_path: str) -> None:
            target = (static_root / rel_path).resolve()
            root = static_root.resolve()
            if root not in target.parents and target != root:
                self.send_error(HTTPStatus.FORBIDDEN, "Forbidden path")
                return
            if target.is_dir():
                self.send_error(HTTPStatus.NOT_FOUND, "File not found")
                return
            self._send_file(target)

        def _handle_api_files(self) -> None:
            files = _list_parquet_files(datasets_root)
            self._send_json({"datasets_root": str(datasets_root), "files": files})

        def _handle_api_schema(self, query: dict[str, list[str]]) -> None:
            if pq is None:
                self._send_json({"error": "pyarrow is not installed."}, status=500)
                return
            file_arg = query.get("file", [""])[0]
            if not file_arg:
                self._send_json({"error": "Missing `file` parameter."}, status=400)
                return
            try:
                path = _resolve_dataset_file(datasets_root, file_arg)
                parquet_file = pq.ParquetFile(path)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)
                return

            schema = parquet_file.schema_arrow
            columns = [{"name": field.name, "type": str(field.type)} for field in schema]
            self._send_json(
                {
                    "file": file_arg,
                    "rows": parquet_file.metadata.num_rows,
                    "row_groups": parquet_file.num_row_groups,
                    "columns": columns,
                }
            )

        def _handle_api_rows(self, query: dict[str, list[str]]) -> None:
            if pq is None:
                self._send_json({"error": "pyarrow is not installed."}, status=500)
                return
            file_arg = query.get("file", [""])[0]
            if not file_arg:
                self._send_json({"error": "Missing `file` parameter."}, status=400)
                return
            try:
                path = _resolve_dataset_file(datasets_root, file_arg)
                parquet_file = pq.ParquetFile(path)
                offset = int(query.get("offset", ["0"])[0])
                limit = min(int(query.get("limit", ["50"])[0]), max_page_size)
                columns_raw = query.get("columns", [""])[0]
                columns = [c for c in columns_raw.split(",") if c] or None
                rows = _read_rows(parquet_file, offset=offset, limit=limit, columns=columns)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)
                return

            self._send_json({"file": file_arg, "offset": offset, "limit": limit, "rows": rows})

        def _read_json_body(self) -> dict[str, Any] | None:
            length_hdr = self.headers.get("Content-Length", "0")
            try:
                length = int(length_hdr)
            except ValueError:
                length = 0
            raw = self.rfile.read(length) if length > 0 else b"{}"
            try:
                parsed = json.loads(raw.decode("utf-8"))
            except (UnicodeDecodeError, json.JSONDecodeError):
                return None
            return parsed if isinstance(parsed, dict) else None

        def _playground_ok(self) -> bool:
            return checkpoints_root is not None and checkpoints_root.exists()

        def _handle_api_playground_checkpoints(self) -> None:
            if not self._playground_ok():
                self._send_json({"checkpoints": [], "disabled": True})
                return
            try:
                from server.playground import discover_checkpoints

                items = discover_checkpoints(checkpoints_root)
            except Exception as exc:
                self._send_json({"error": str(exc), "checkpoints": []}, status=500)
                return
            self._send_json({"checkpoints": items, "disabled": False})

        def _handle_api_playground_sae(self) -> None:
            if not self._playground_ok():
                self._send_json({"bundles": [], "disabled": True})
                return
            try:
                from server.playground import discover_sae_bundles

                items = discover_sae_bundles(checkpoints_root)
            except Exception as exc:
                self._send_json({"error": str(exc), "bundles": []}, status=500)
                return
            self._send_json({"bundles": items, "disabled": False})

        def _handle_api_playground_generate(self) -> None:
            if not self._playground_ok():
                self._send_json({"error": "Playground disabled (checkpoints root missing)."}, status=503)
                return
            body = self._read_json_body()
            if body is None:
                self._send_json({"error": "Invalid JSON body."}, status=400)
                return
            cid = str(body.get("checkpoint_id", "")).strip()
            prompt = str(body.get("prompt", "")).strip()
            if not cid or not prompt:
                self._send_json({"error": "checkpoint_id and prompt are required."}, status=400)
                return
            max_new = int(body.get("max_new_tokens", 128))
            max_in = int(body.get("max_input_length", 2048))
            try:
                from server.playground import discover_checkpoints, run_generate

                valid = {x["id"] for x in discover_checkpoints(checkpoints_root)}
                if cid not in valid:
                    self._send_json({"error": "Unknown checkpoint_id."}, status=400)
                    return
                result = run_generate(
                    checkpoints_root=checkpoints_root,
                    checkpoint_id=cid,
                    prompt=prompt,
                    max_new_tokens=max_new,
                    max_input_length=max_in,
                )
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
                return
            if "error" in result:
                self._send_json(result, status=400)
                return
            self._send_json(result)

        def _handle_api_playground_heatmap(self) -> None:
            if not self._playground_ok():
                self._send_json({"error": "Playground disabled (checkpoints root missing)."}, status=503)
                return
            body = self._read_json_body()
            if body is None:
                self._send_json({"error": "Invalid JSON body."}, status=400)
                return
            cid = str(body.get("checkpoint_id", "")).strip()
            sae_id = str(body.get("sae_id", "")).strip()
            text = str(body.get("text", "")).strip()
            try:
                layer = int(body.get("layer", -1))
                feature = int(body.get("feature", -1))
            except (TypeError, ValueError):
                self._send_json({"error": "layer and feature must be integers."}, status=400)
                return
            max_len = int(body.get("max_length", 512))
            if not cid or not sae_id or not text:
                self._send_json({"error": "checkpoint_id, sae_id, and text are required."}, status=400)
                return
            if layer < 0 or feature < 0:
                self._send_json({"error": "layer and feature must be non-negative."}, status=400)
                return
            try:
                from server.playground import discover_checkpoints, discover_sae_bundles, run_feature_heatmap

                valid_ckpt = {x["id"] for x in discover_checkpoints(checkpoints_root)}
                valid_sae = {x["id"] for x in discover_sae_bundles(checkpoints_root)}
                if cid not in valid_ckpt:
                    self._send_json({"error": "Unknown checkpoint_id."}, status=400)
                    return
                if sae_id not in valid_sae:
                    self._send_json({"error": "Unknown sae_id."}, status=400)
                    return
                result = run_feature_heatmap(
                    checkpoints_root=checkpoints_root,
                    checkpoint_id=cid,
                    sae_id=sae_id,
                    layer=layer,
                    feature=feature,
                    text=text,
                    max_length=max_len,
                )
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
                return
            if "error" in result:
                self._send_json(result, status=400)
                return
            self._send_json(result)

        def _handle_api_playground_sae_activations(self) -> None:
            if not self._playground_ok():
                self._send_json({"error": "Playground disabled (checkpoints root missing)."}, status=503)
                return
            body = self._read_json_body()
            if body is None:
                self._send_json({"error": "Invalid JSON body."}, status=400)
                return
            cid = str(body.get("checkpoint_id", "")).strip()
            sae_id = str(body.get("sae_id", "")).strip()
            text = str(body.get("text", "")).strip()
            try:
                layer = int(body.get("layer", -1))
            except (TypeError, ValueError):
                self._send_json({"error": "layer must be an integer."}, status=400)
                return
            max_len = int(body.get("max_length", 512))
            if not cid or not sae_id or not text:
                self._send_json({"error": "checkpoint_id, sae_id, and text are required."}, status=400)
                return
            if layer < 0:
                self._send_json({"error": "layer must be non-negative."}, status=400)
                return
            try:
                from server.playground import discover_checkpoints, discover_sae_bundles, run_sae_activations_json

                valid_ckpt = {x["id"] for x in discover_checkpoints(checkpoints_root)}
                valid_sae = {x["id"] for x in discover_sae_bundles(checkpoints_root)}
                if cid not in valid_ckpt:
                    self._send_json({"error": "Unknown checkpoint_id."}, status=400)
                    return
                if sae_id not in valid_sae:
                    self._send_json({"error": "Unknown sae_id."}, status=400)
                    return
                result = run_sae_activations_json(
                    checkpoints_root=checkpoints_root,
                    checkpoint_id=cid,
                    sae_id=sae_id,
                    layer=layer,
                    text=text,
                    max_length=max_len,
                )
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=500)
                return
            if "error" in result:
                self._send_json(result, status=400)
                return
            self._send_json(result)

        def _handle_api_sample(self, query: dict[str, list[str]]) -> None:
            if pq is None:
                self._send_json({"error": "pyarrow is not installed."}, status=500)
                return
            file_arg = query.get("file", [""])[0]
            if not file_arg:
                self._send_json({"error": "Missing `file` parameter."}, status=400)
                return
            try:
                path = _resolve_dataset_file(datasets_root, file_arg)
                parquet_file = pq.ParquetFile(path)
                total_rows = parquet_file.metadata.num_rows
                limit = min(int(query.get("limit", ["30"])[0]), max_page_size)
                max_offset = max(0, total_rows - limit)
                offset = random.randint(0, max_offset) if max_offset > 0 else 0
                rows = _read_rows(parquet_file, offset=offset, limit=limit, columns=None)
            except Exception as exc:
                self._send_json({"error": str(exc)}, status=400)
                return
            self._send_json({"file": file_arg, "offset": offset, "limit": limit, "rows": rows})

        def _normalize_path(self, raw_path: str) -> str:
            path = urlparse(raw_path).path
            if len(path) > 1 and path.endswith("/"):
                return path.rstrip("/")
            return path

        def do_GET(self) -> None:  # noqa: N802
            parsed = urlparse(self.path)
            path = self._normalize_path(self.path)
            query = parse_qs(parsed.query)

            if path == "/":
                self._handle_index()
                return
            if path.startswith("/static/"):
                rel = path[len("/static/") :].lstrip("/")
                self._handle_static(rel)
                return
            if path.startswith("/reports"):
                rel = path[len("/reports") :].lstrip("/")
                self._handle_reports(rel)
                return
            if path == "/api/parquet/files":
                self._handle_api_files()
                return
            if path == "/api/parquet/schema":
                self._handle_api_schema(query)
                return
            if path == "/api/parquet/rows":
                self._handle_api_rows(query)
                return
            if path == "/api/parquet/sample":
                self._handle_api_sample(query)
                return
            if path == "/api/playground/checkpoints":
                self._handle_api_playground_checkpoints()
                return
            if path == "/api/playground/sae-bundles":
                self._handle_api_playground_sae()
                return
            self._finish_request_unmatched(path, "GET")

        def do_POST(self) -> None:  # noqa: N802
            path = self._normalize_path(self.path)
            if path == "/api/playground/generate":
                self._handle_api_playground_generate()
                return
            if path == "/api/playground/feature-heatmap":
                self._handle_api_playground_heatmap()
                return
            if path == "/api/playground/sae-activations":
                self._handle_api_playground_sae_activations()
                return
            self._finish_request_unmatched(path, "POST")

    return ServerHandler


def main() -> int:
    args = parse_args()
    reports_root = Path(args.reports_root).expanduser().resolve()
    datasets_root = Path(args.datasets_root).expanduser().resolve()

    if not reports_root.exists():
        raise FileNotFoundError(f"Reports root does not exist: {reports_root}")
    if not datasets_root.exists():
        raise FileNotFoundError(f"Datasets root does not exist: {datasets_root}")

    cr = Path(args.checkpoints_root).expanduser().resolve()
    checkpoints_root: Path | None = cr if cr.exists() else None
    if checkpoints_root is None:
        print(f"[sae-serve] checkpoints root missing or not found: {cr} (playground disabled)")

    handler = _build_handler(
        reports_root=reports_root,
        datasets_root=datasets_root,
        max_page_size=max(1, args.max_page_size),
        checkpoints_root=checkpoints_root,
    )
    server = ThreadingHTTPServer((args.host, args.port), handler)
    url_host = "127.0.0.1" if args.host in {"0.0.0.0", "::"} else args.host
    print(f"[sae-serve] reports root: {reports_root}")
    print(f"[sae-serve] datasets root: {datasets_root}")
    print(f"[sae-serve] app: http://{url_host}:{args.port}/")
    print(f"[sae-serve] reports: http://{url_host}:{args.port}/reports/")
    if checkpoints_root is not None:
        print(f"[sae-serve] playground checkpoints: {checkpoints_root}")
    print("[sae-serve] press Ctrl+C to stop")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print("\n[sae-serve] stopped")
    finally:
        server.server_close()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

