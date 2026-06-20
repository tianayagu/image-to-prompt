import os
import sys
import json
import base64
from http.server import BaseHTTPRequestHandler

# --- 配置 ---
ZHIPU_API_KEY = "84de919415324936959447ae6aa2f22e.qm2T8xVsNvlLx7T6"
ZHIPU_API_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
ZHIPU_MODEL = "glm-5v-turbo"

BASE_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def load_template():
    paths = [
        os.path.join(BASE_DIR, "提示词模版.json"),
    ]
    for p in paths:
        if os.path.exists(p):
            with open(p, "r", encoding="utf-8-sig") as f:
                return f.read()
    return ""


def build_system_prompt():
    template = load_template()
    parts = template.split("[SYSTEM]")
    if len(parts) > 1:
        system_content = parts[1].split("[USER]")[0].strip()
    else:
        system_content = template.strip()
    return f"""You are an image-to-structured-prompt converter. Your task:

1. Carefully analyze the uploaded image — identify all subjects, objects, composition, colors, lighting, style, mood, text elements, and layout.
2. Based on your analysis, output a structured JSON prompt following EXACTLY the format specification below.

## FORMAT SPECIFICATION:
{system_content}

IMPORTANT: 
- Output ONLY the minified single-line JSON, no markdown fences, no extra text.
- The final character must be the closing }} of the root JSON object.
- Write all desc, background, and high_level_description in English.
- Preserve any visible text in the image in its original language in the text field.
"""


class handler(BaseHTTPRequestHandler):
    def do_GET(self):
        if self.path == "/" or self.path == "/index.html":
            html_path = os.path.join(BASE_DIR, "templates", "index.html")
            with open(html_path, "r", encoding="utf-8") as f:
                html = f.read()
            self.send_response(200)
            self.send_header("Content-Type", "text/html; charset=utf-8")
            self.end_headers()
            self.wfile.write(html.encode("utf-8"))
        else:
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b"Not Found")

    def do_POST(self):
        if self.path == "/api/analyze":
            try:
                content_type = self.headers.get("Content-Type", "")
                content_length = int(self.headers.get("Content-Length", 0))
                body = self.rfile.read(content_length)

                # 解析 multipart/form-data
                boundary = content_type.split("boundary=")[1].strip()
                image_bytes = parse_multipart(body, boundary)

                if image_bytes is None:
                    self._json_response(400, {"error": "未找到图片数据"})
                    return

                # 计算aspect ratio
                try:
                    from PIL import Image
                    import io
                    img = Image.open(io.BytesIO(image_bytes))
                    w, h = img.size
                    ar = f"{w}:{h}"
                except Exception:
                    ar = "1:1"

                # Base64
                image_base64 = base64.b64encode(image_bytes).decode("utf-8")
                data_url = f"data:image/png;base64,{image_base64}"

                # 构建请求
                import urllib.request
                system_prompt = build_system_prompt()
                payload = json.dumps({
                    "model": ZHIPU_MODEL,
                    "messages": [
                        {"role": "system", "content": system_prompt},
                        {
                            "role": "user",
                            "content": [
                                {"type": "image_url", "image_url": {"url": data_url}},
                                {"type": "text", "text": f"TARGET IMAGE ASPECT RATIO: {ar}.\nDescribe this image in detail and convert to the specified JSON format."},
                            ],
                        },
                    ],
                    "temperature": 0.7,
                    "max_tokens": 4096,
                }).encode("utf-8")

                req = urllib.request.Request(
                    ZHIPU_API_URL,
                    data=payload,
                    headers={
                        "Authorization": f"Bearer {ZHIPU_API_KEY}",
                        "Content-Type": "application/json",
                    },
                )
                with urllib.request.urlopen(req, timeout=60) as resp:
                    resp_data = json.loads(resp.read().decode("utf-8"))

                if "choices" in resp_data and len(resp_data["choices"]) > 0:
                    raw_output = resp_data["choices"][0]["message"]["content"].strip()
                    if raw_output.startswith("```"):
                        lines = raw_output.split("\n")
                        raw_output = "\n".join(lines[1:-1]) if lines[-1].strip() == "```" else "\n".join(lines[1:])
                        raw_output = raw_output.strip()
                    try:
                        parsed = json.loads(raw_output)
                        self._json_response(200, {"success": True, "result": parsed, "raw": raw_output})
                    except json.JSONDecodeError:
                        self._json_response(200, {"success": True, "result": None, "raw": raw_output, "warning": "返回内容不是有效JSON"})
                else:
                    err = resp_data.get("error", {}).get("message", "未知错误")
                    self._json_response(500, {"error": f"API调用失败: {err}"})
            except Exception as e:
                self._json_response(500, {"error": f"处理失败: {str(e)}"})
        else:
            self.send_response(404)
            self.end_headers()
            self.wfile.write(b"Not Found")

    def _json_response(self, status, data):
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Access-Control-Allow-Origin", "*")
        self.end_headers()
        self.wfile.write(json.dumps(data, ensure_ascii=False).encode("utf-8"))


def parse_multipart(body, boundary):
    """简单解析 multipart/form-data，提取图片数据"""
    boundary_bytes = boundary.encode("utf-8")
    parts = body.split(b"--" + boundary_bytes)
    for part in parts:
        if b"Content-Disposition" in part and b"filename=" in part:
            header_end = part.find(b"\r\n\r\n")
            if header_end == -1:
                continue
            data = part[header_end + 4:]
            if data.endswith(b"\r\n"):
                data = data[:-2]
            return data
    return None
