from diffusers import StableDiffusionPipeline
import torch
import feedparser
import requests
import re
import os

RSS_FEED_URL = "http://feeds.bbci.co.uk/news/world/rss.xml"
MAX_ARTICLES = 8 #가져올 최대 기사 수

def make_image(prompt: str):
    # 사용할 Stable Diffusion 모델을 지정.
    model_id = "runwayml/stable-diffusion-v1-5"

    # GPU 사용 설정(GPU 필요)
    device = "cuda"

    # 파이프라인 로드
    pipe = StableDiffusionPipeline.from_pretrained(model_id, torch_dtype=torch.float16 if device == "cuda" else torch.float32)
    pipe.to(device)

    # 이미지 생성
    image = pipe(prompt).images[0] # pipe(prompt)는 DiffusionPipelineOutput 객체를 반환합니다.

    # 파일명과 저장 경로를 지정
    output_path = f"image.png"
    image.save(output_path)

    print(f"이미지가 로컬에 성공적으로 저장되었습니다: {output_path}")
    return output_path


def get_realtime_data(url: str) -> str:
    print("1. 기사 수집중...")
    try:
        feed = feedparser.parse(url)
        entries = getattr(feed, "entries", [])
        if not entries:
            # 직접 요청으로 재시도
            try:
                r = requests.get(url, headers={"User-Agent": "Mozilla/5.0"}, timeout=10)
                feed = feedparser.parse(r.text)
                entries = getattr(feed, "entries", [])
            except Exception as e:
                return f"오류: RSS를 가져오는 중 실패했습니다: {e}"

        if not entries:
            return "오류: RSS 피드에 항목이 없습니다."

        snippets = []
        for entry in entries[:MAX_ARTICLES]:
            title = getattr(entry, "title", "") or ""
            summary = getattr(entry, "summary", "") or getattr(entry, "description", "") or ""
            # content 필드가 있을 경우 합치기
            content = ""
            if hasattr(entry, "content") and entry.content:
                try:
                    content = " ".join([c.value for c in entry.content if hasattr(c, "value")])
                except Exception:
                    content = str(entry.content)
            # HTML 제거
            clean_summary = re.sub(r"<[^>]+>", "", (summary or content)).strip()
            snippets.append(f"- 제목: {title}\n  요약: {clean_summary}\n")

        return "\n".join(snippets)

    except Exception as e:
        return f"오류: RSS 피드 파싱 중 문제가 발생했습니다: {e}"
def add_text_to_image(image_path: str, text_content: str, font_size=40):
    """
    저장된 이미지 파일에 텍스트를 추가하고 덮어씁니다.
    """
    try:
        img = Image.open(image_path).convert("RGBA")
        draw = ImageDraw.Draw(img)
        
        # 폰트 설정 (시스템에 해당 폰트가 있어야 합니다. 없으면 기본 폰트를 사용합니다.)
        try:
            # 예시: Arial 폰트 사용 (시스템에 따라 경로가 다를 수 있습니다.)
            # 윈도우: "arial.ttf" 또는 "C:/Windows/Fonts/Arial.ttf"
            # 리눅스/맥: "arial.ttf" 또는 시스템 폰트명
            font = ImageFont.truetype("arial.ttf", font_size)
        except IOError:
            print("경고: 폰트 파일을 찾을 수 없습니다. 기본 폰트를 사용합니다.")
            font = ImageFont.load_default()

        # 텍스트 위치 및 색상 설정
        # 텍스트를 이미지 하단 중앙에 배치합니다.
        text_width, text_height = draw.textsize(text_content, font=font)
        image_width, image_height = img.size
        
        # 텍스트 시작 위치 계산 (x: 중앙, y: 하단에서 50px 위)
        x = (image_width - text_width) / 2
        y = image_height - text_height - 50 
        
        # 텍스트 배경을 위한 간단한 사각형 (선택 사항)
        # draw.rectangle([(x - 10, y - 10), (x + text_width + 10, y + text_height + 10)], fill=(0, 0, 0, 150)) # 검은색 반투명 배경
        
        # 텍스트 그리기 (흰색)
        draw.text((x, y), text_content, font=font, fill=(255, 255, 255, 255))
        
        # 변경된 이미지를 다시 저장
        img.save(image_path)
        print(f"✅ 이미지에 텍스트가 성공적으로 삽입되었습니다: '{text_content}'")
        
    except Exception as e:
        print(f"❌ 이미지에 텍스트 삽입 중 오류 발생: {e}")

def make_rag_prompt_for_image():
    #수집된 상위 기사들을 기반으로 이미지 생성용 프롬프트 문자열을 직접 생성하여 반환.
    news_data = get_realtime_data(RSS_FEED_URL)
    if news_data.startswith("오류"):
        print("2. ❌ 정보 수집 실패:", news_data)
        return ""

    print("2. 📝 수집된 기사로 프롬프트 생성 중...")

    style_suffix = "**photorealistic, cinematic photography, high-resolution, extremely sharp focus, dramatic lighting, documentary style, color grading**"
    # 원하는 기사 인덱스 선택 (0~MAX_ARTICLES-1)
    article_index = 4
    
    lines = news_data.splitlines()
    # article_index번째 기사의 제목 라인 찾기
    title_lines = [i for i, line in enumerate(lines) if line.startswith("- 제목:")]
    
    if article_index < len(title_lines):
        first_line = lines[title_lines[article_index]]
        m = re.match(r"- 제목:\s*(.+)", first_line)
        topic = m.group(1) if m else "current global event"
    else:
        topic = "current global event"
    
    generated_prompt = f"{topic}, {style_suffix}"

    # 한 줄로 정리
    final_prompt = " ".join(generated_prompt.split())
    return final_prompt, topic

if __name__ == "__main__":
    image_prompt, topic = make_rag_prompt_for_image()
    
    if image_prompt:
        output_path = make_image(image_prompt)
        
        # 💡 이미지에 텍스트를 삽입하는 단계 추가
        # 삽입할 텍스트는 기사의 제목이나 핵심 주제(topic)를 사용합니다.
        text_to_insert = f"BBC News: {topic}" 
        add_text_to_image(output_path, text_to_insert)
        
        print(f"생성된 이미지 주제: {topic}")
        # 생성된 이미지 열기
        os.startfile(os.path.abspath(output_path))
    else:
        print("프롬프트 생성에 실패하여 이미지 생성을 건너뜁니다.")