
"""Draw explanatory portfolio figures from fixed schematic data. No model or dataset inputs."""
import argparse
from functools import lru_cache
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

INK = "#192d42"
MUTED = "#405a70"
EDGE = "#bacbd8"
GRID = "#633b9b"
QUERY = "#086b5e"
COVERAGE = "#215a92"
PAPER = "#ffffff"
SCALE = 2


class Figure:
    def __init__(self, height, font, bold_font):
        self.image = Image.new("RGB", (1100*SCALE, height*SCALE), PAPER)
        self.draw = ImageDraw.Draw(self.image)
        self.font_file = font
        self.bold_file = bold_font
        self.box((1,1,1098,height-2), PAPER, EDGE)

    @lru_cache
    def font(self, size, bold):
        return ImageFont.truetype(self.bold_file if bold else self.font_file, size*SCALE)

    def text(self, x, y, value, size=24, bold=False, fill=INK, anchor="lm"):
        self.draw.text((x*SCALE,y*SCALE), value, font=self.font(size,bold), anchor=anchor, fill=fill)

    def box(self, box, fill, outline=None):
        self.draw.rectangle(tuple(v*SCALE for v in box), fill=fill, outline=outline, width=SCALE)

    def token(self, x, y, color):
        self.draw.ellipse(tuple(SCALE*v for v in (x-5,y-5,x+5,y+5)),fill=color)

    def arrow(self, x, y):
        self.draw.line((x*SCALE,y*SCALE,x*SCALE,(y+15)*SCALE), fill=MUTED, width=2*SCALE)
        self.draw.polygon([(x*SCALE,(y+21)*SCALE),((x-5)*SCALE,(y+14)*SCALE),
                           ((x+5)*SCALE,(y+14)*SCALE)], fill=MUTED)

    def title(self, heading, detail):
        self.text(44,43,heading,30,True)
        self.text(44,82,detail,21,fill=MUTED)

    def save(self, path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.image.save(path,optimize=True)


def study1(font, bold):
    f = Figure(602,font,bold)
    f.title("Study1 · 공간별 최소 토큰 보장", "알고리즘 개념도 · 동일한 4×4 Local 영역과 최종 토큰 예산")
    pure = [3,2,0,1,2,1,2,0,3,2,2,1,0,1,2,2]
    floor = [2,1,1,1,2,1,2,1,2,2,2,1,1,1,2,2]
    assert sum(pure)==sum(floor)==24
    for x, title, sub, counts, anchored in [
        (44,"Pure Coverage","공간 제약 없이 전역 Coverage로 선택",pure,False),
        (565,"Spatial Floor + Coverage","영역별 대표 16개 → Coverage로 48개 추가",floor,True),
    ]:
        f.box((x,118,x+491,471),"#f4f8fc",EDGE)
        f.text(x+23,151,title,26,True)
        f.text(x+23,185,sub,20)
        for i,count in enumerate(counts):
            dx,dy=x+125+i%4*60,223+i//4*50
            f.box((dx,dy,dx+60,dy+50),"#fff1dd" if count==0 else PAPER,EDGE)
            for j in range(count):
                f.token(dx+14+16*j,dy+25,GRID if anchored and j==0 else COVERAGE)
        f.text(x+246,444,"최종 64개",25,True,anchor="mm")
    for x,color,label in [(68,COVERAGE,"Coverage로 선택"),(380,GRID,"영역별 대표"),(696,"#e5b96e","빈 영역 예시")]:
        f.token(x,504,color)
        f.text(x+16,504,label,21)
    f.text(44,552,"토큰 위치와 개수는 선택 원리를 설명하기 위해 단순화한 예시다.",20,fill=MUTED)
    f.text(44,577,"점은 실제 입력이나 64개 실험 결과를 나타내지 않으며, 전역 후보는 격자에 그리지 않았다.",19,fill=MUTED)
    return f


def study4(font,bold):
    f = Figure(925,font,bold)
    f.title("Study4 · Grid-Query Attention + Coverage (D)", "알고리즘 개념도 · 첫 Decoder Prefill 전의 선택 절차")
    stages = [
        ("전체 시각 토큰 832개 또는 1,088개", "", None),
        ("Local/Global 토큰을 원본 이미지 좌표계에 대응", "", None),
        ("5×5 공간 분할", "", None),
        ("각 영역에서 질문 Attention이 가장 높은 토큰 하나 선택",
         "압축 전 입력에서 첫 Decoder 층의 Q/K로 점수를 계산", GRID),
        ("초기 대표 토큰 25개 확보", "", GRID),
        ("초기 25개에서 이어서 39개 추가 선택",
         "질문 가중 Coverage 증가량이 가장 큰 토큰을 반복 선택", COVERAGE),
        ("최종 시각 토큰 64개", "", None),
        ("선택된 시각 토큰과 비시각 토큰으로 언어모델 추론",
         "선택 후 첫 Prefill을 시작", None),
    ]
    for i,(label, detail, color) in enumerate(stages):
        y=114+i*96
        f.box((100,y,1000,y+70),color or "#eef4f9",color or EDGE)
        fill=PAPER if color else INK
        f.text(550,y+(24 if detail else 35),label,25,True,fill,anchor="mm")
        if detail:
            f.text(550,y+51,detail,20,fill=fill,anchor="mm")
        if i<len(stages)-1:
            f.arrow(550,y+73)
    f.text(44,895,"보라색 · 영역별 대표 선택    파란색 · 질문 가중 Coverage 추가 선택",20,fill=MUTED)
    return f


def study5(font,bold):
    f = Figure(758,font,bold)
    f.title("Study5 · 동일한 K64에서 선택 기준 분리", "알고리즘 개념도 · 막대의 길이는 토큰 개수")
    palette = {"Coverage":COVERAGE,"영역별 Query Attention":GRID,"전역 Query Attention":QUERY}
    for x,(label,color) in zip((44,312,690),palette.items()):
        f.box((x,111,x+22,133),color)
        f.text(x+32,122,label,21)
    arms = {
        "A":[("Coverage",64)], "D":[("영역별 Query Attention",25),("Coverage",39)],
        "G":[("전역 Query Attention",25),("Coverage",39)], "H":[("전역 Query Attention",64)],
        "I":[("영역별 Query Attention",25),("전역 Query Attention",39)],
    }
    for i,(arm,parts) in enumerate(arms.items()):
        y=163+i*66
        f.text(66,y+24,arm,29,True)
        x=111
        assert sum(k for _,k in parts)==64
        for label,n in parts:
            width=n*14
            f.box((x,y,x+width-1,y+48),palette[label])
            f.text(x+width/2,y+24,f"{label} {n}개",22,True,PAPER,anchor="mm")
            x+=width
    f.text(44,517,"비교마다 고정하는 조건",24,True)
    for i,(name,message) in enumerate([
        ("D–G · 주 비교","Coverage 추가 선택을 고정하고 초기 선택의 공간 제약을 비교"),
        ("D–I","같은 영역별 초기 25개에서 나머지 39개의 선택 기준을 비교"),
        ("G–H","같은 전역 Attention 상위 25개에서 나머지 39개의 선택 기준을 비교"),
        ("I–H","Attention 기반 선택에서 초기 공간 제약을 비교"),
    ]):
        y=554+i*36
        f.text(44,y,name,21,True)
        f.text(206,y,message,21)
    f.text(44,719,"A와 H는 시작점 25개를 따로 고정하지 않고 전체 64개를 선택한다.",20,fill=MUTED)
    return f


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--font",required=True,help="Path to a Korean-capable TrueType font")
    parser.add_argument("--bold-font",help="Path to the bold face of the Korean font")
    parser.add_argument("--output-root",type=Path,default=Path(__file__).resolve().parents[1])
    args = parser.parse_args()
    for generate, path in [
        (study1,"research/first_study/figures/SPATIAL_FLOOR_CONCEPT.png"),
        (study4,"study4/docs/figures/GRID_QUERY_COVERAGE_CONCEPT.png"),
        (study5,"study5/docs/figures/K64_ABLATION_CONCEPT.png"),
    ]:
        generate(args.font,args.bold_font or args.font).save(args.output_root/path)


if __name__ == "__main__":
    main()
