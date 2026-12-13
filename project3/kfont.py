"""그림 속 한글 표기를 위한 matplotlib 글꼴 설정 (macOS·Kaggle 공통)."""
import matplotlib
from matplotlib import font_manager

CANDIDATES = ["NanumGothic", "Apple SD Gothic Neo", "AppleGothic", "Noto Sans CJK KR", "Noto Sans KR", "Malgun Gothic"]


EXTRA = ["/usr/share/fonts/truetype/nanum/NanumGothic.ttf", "/usr/share/fonts/truetype/nanum/NanumGothicBold.ttf"]


def use_korean_font():
    import os
    for f in EXTRA:   # Kaggle/Linux: apt-get install fonts-nanum 으로 설치한 글꼴을 등록
        if os.path.exists(f):
            font_manager.fontManager.addfont(f)
    names = {f.name for f in font_manager.fontManager.ttflist}
    for c in CANDIDATES:
        if c in names:
            matplotlib.rcParams["font.family"] = c
            matplotlib.rcParams["axes.unicode_minus"] = False
            return c
    print("경고: 한글 글꼴을 찾지 못했습니다 (예: apt-get install fonts-nanum 후 다시 실행).")
    return None
