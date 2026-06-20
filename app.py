import os
import json
import base64
import requests
from flask import Flask, render_template, request, jsonify
from PIL import Image
import io

app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 16 * 1024 * 1024  # 16MB

ZHIPU_API_KEY = "84de919415324936959447ae6aa2f22e.qm2T8xVsNvlLx7T6"
ZHIPU_API_URL = "https://open.bigmodel.cn/api/paas/v4/chat/completions"
ZHIPU_MODEL = "glm-5v-turbo"


def load_template():
    """加载提示词模板"""
    # 尝试多个路径
    possible_paths = [
        os.path.join(os.path.dirname(os.path.abspath(__file__)), "提示词模版.json"),
        os.path.join(os.getcwd(), "提示词模版.json"),
        r"E:\codex\工作空空间\提示词模版.json",
    ]
    for template_path in possible_paths:
        if os.path.exists(template_path):
            try:
                with open(template_path, "r", encoding="utf-8-sig") as f:
                    content = f.read()
                print(f"[OK] Template loaded from: {template_path} ({len(content)} chars)")
                return content
            except Exception as e:
                print(f"[WARN] Failed to read {template_path}: {e}")
    print("[ERROR] Template file not found!")
    return ""


def build_system_prompt():
    template = load_template()
    parts = template.split("[SYSTEM]")
    if len(parts) > 1:
        system_content = parts[1].split("[USER]")[0].strip()
    else:
        system_content = template.strip()

    prompt = f"""You are an image-to-structured-prompt converter. Your task:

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
    return prompt


def get_aspect_ratio(image_bytes):
    try:
        img = Image.open(io.BytesIO(image_bytes))
        w, h = img.size
        ratios = {
            (1, 1): "1:1",
            (4, 3): "4:3",
            (3, 4): "3:4",
            (3, 2): "3:2",
            (2, 3): "2:3",
            (16, 9): "16:9",
            (9, 16): "9:16",
            (5, 4): "5:4",
            (4, 5): "4:5",
        }
        for (rw, rh), label in ratios.items():
            if abs(w/h - rw/rh) < 0.05:
                return label
        return f"{w}:{h}"
    except Exception:
        return "1:1"


@app.route("/")
def index():
    return render_template("index.html")


@app.route("/api/analyze", methods=["POST"])
def analyze_image():
    if "image" not in request.files:
        return jsonify({"error": "未上传图片"}), 400

    file = request.files["image"]
    if file.filename == "":
        return jsonify({"error": "未选择文件"}), 400

    try:
        image_bytes = file.read()
        aspect_ratio = get_aspect_ratio(image_bytes)

        image_base64 = base64.b64encode(image_bytes).decode("utf-8")
        mime_type = file.content_type or "image/png"
        data_url = f"data:{mime_type};base64,{image_base64}"

        system_prompt = build_system_prompt()
        headers = {
            "Authorization": f"Bearer {ZHIPU_API_KEY}",
            "Content-Type": "application/json",
        }
        payload = {
            "model": ZHIPU_MODEL,
            "messages": [
                {"role": "system", "content": system_prompt},
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "image_url",
                            "image_url": {"url": data_url},
                        },
                        {
                            "type": "text",
                            "text": f"TARGET IMAGE ASPECT RATIO: {aspect_ratio}.\nDescribe this image in detail and convert to the specified JSON format.",
                        },
                    ],
                },
            ],
            "temperature": 0.7,
            "max_tokens": 4096,
        }

        resp = requests.post(ZHIPU_API_URL, headers=headers, json=payload, timeout=60)
        resp_data = resp.json()

        if "choices" in resp_data and len(resp_data["choices"]) > 0:
            raw_output = resp_data["choices"][0]["message"]["content"].strip()

            if raw_output.startswith("```"):
                lines = raw_output.split("\n")
                raw_output = "\n".join(lines[1:-1]) if lines[-1].strip() == "```" else "\n".join(lines[1:])
                raw_output = raw_output.strip()

            try:
                parsed = json.loads(raw_output)
                return jsonify({
                    "success": True,
                    "result": parsed,
                    "raw": raw_output,
                })
            except json.JSONDecodeError:
                return jsonify({
                    "success": True,
                    "result": None,
                    "raw": raw_output,
                    "warning": "返回内容不是有效JSON，已显示原始文本",
                })
        else:
            error_msg = resp_data.get("error", {}).get("message", "未知错误")
            return jsonify({"error": f"API调用失败: {error_msg}"}), 500

    except requests.exceptions.Timeout:
        return jsonify({"error": "API请求超时，请重试"}), 504
    except Exception as e:
        return jsonify({"error": f"处理失败: {str(e)}"}), 500


if __name__ == "__main__":
    app.run(debug=False, host="0.0.0.0", port=5000)
