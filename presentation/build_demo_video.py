"""Turn the screenshots into a narrated, captioned MP4 (macOS `say` + ffmpeg)."""
import subprocess, textwrap
from pathlib import Path
from PIL import Image, ImageDraw, ImageFont

D = Path(__file__).parent
SHOTS, FR = D / "demo_frames" / "shots", D / "demo_frames" / "video"
FR.mkdir(exist_ok=True)
W, H = 1920, 1080
FONT = "/System/Library/Fonts/Helvetica.ttc"
INK, PAPER, BLUE, RED = (20, 33, 61), (247, 246, 242), (33, 102, 172), (178, 24, 43)

SCENES = [
    ("title", "Explainable semantic textual similarity. A short demo of the project's web app."),
    ("01_overview", "You type two sentences and pick a model in the sidebar. The app scores how similar they "
                    "are, from 0 to 5, in a few dozen milliseconds, and shows the model's size."),
    ("03_explanation", "Below the score, each word is coloured by the chosen explanation: blue words raise the "
                       "similarity, red words lower it. Here, “man” and “instrument” are the weakest matches."),
    ("04_negation_top", "The negation example: “You should do it” versus “You should never do it”. "
                        "The alignment model M3 still gives 3.88 out of 5."),
    ("05_negation_words", "Its exact explanation shows why: “never” is the most negative word, but it is one word "
                          "among several well-matched ones, so the average barely moves."),
    ("06_negation_heatmap", "The token similarity matrix confirms it: the column for “never” matches nothing "
                            "in the first sentence."),
    ("07_cross_occlusion", "With the cross-encoder and occlusion, the score drops to 2.22, and occlusion puts "
                           "almost all the weight on “never”."),
    ("08_compare", "The Compare tab scores the same pair with the three models side by side, with their speed "
                   "and size."),
    ("09_word_order", "Word order: “The dog chased the cat” versus “The cat chased the dog”. M3 says 4.78, "
                      "almost equivalent."),
    ("10_word_order_heatmap", "Each word aligns with its exact twin, so no word looks different. Word order fools "
                              "every model trained on STS-B."),
    ("11_antonym", "Antonyms: “higher” and “lower” are marked in red, but the score stays at 4.14, the same "
                   "dilution as with negation."),
    ("12_empty_warning", "Invalid input, such as an empty sentence, gives a clear warning instead of an error."),
    ("13_about", "The About tab summarises the main results and suggests examples to try."),
    ("end", "The app runs locally with streamlit run app.py, or from the Docker image."),
]


def font(size):
    return ImageFont.truetype(FONT, size)


def card(kind):
    im = Image.new("RGB", (W, H), INK)
    d = ImageDraw.Draw(im)
    chips = [("A", (156, 196, 228)), ("man", (79, 143, 198)), ("is", (156, 196, 228)), ("not", RED),
             ("playing", (79, 143, 198)), ("a", (156, 196, 228)), ("guitar", (79, 143, 198))]
    if kind == "title":
        d.text((160, 300), "CENTRALESUPÉLEC · NLP FINAL PROJECT · OPTION 6", font=font(30), fill=(191, 203, 224))
        d.text((160, 360), "Explainable Semantic", font=font(110), fill=PAPER)
        d.text((160, 480), "Textual Similarity", font=font(110), fill=PAPER)
        d.text((160, 630), "Demo of the Streamlit app", font=font(48), fill=(191, 203, 224))
        x = 160
        for w, c in chips:
            tw = d.textlength(w, font=font(46))
            d.rounded_rectangle((x, 760, x + tw + 40, 836), 12, fill=c)
            d.text((x + 20, 772), w, font=font(46), fill=PAPER if c in (RED, (79, 143, 198)) else INK)
            x += tw + 56
    else:
        d.text((160, 360), "Try it yourself", font=font(100), fill=PAPER)
        d.text((160, 520), "streamlit run app.py", font=font(54), fill=(191, 203, 224))
        d.text((160, 600), "docker build -t nlp-project .  &&  docker run -p 8501:8501 nlp-project",
               font=font(40), fill=(191, 203, 224))
        d.text((160, 720), "Code, report and results: github.com/ylguet/sts-explain", font=font(40),
               fill=(191, 203, 224))
    return im


def captioned(path, text):
    im = Image.open(path).convert("RGB").resize((W, H))
    lines = textwrap.wrap(text, 92)
    f = font(36)
    band_h = 40 + 50 * len(lines)
    overlay = Image.new("RGBA", (W, band_h), (20, 33, 61, 225))
    im.paste(overlay, (0, H - band_h), overlay)
    d = ImageDraw.Draw(im)
    for i, line in enumerate(lines):
        d.text((W // 2, H - band_h + 20 + 50 * i + 22), line, font=f, fill=PAPER, anchor="mm")
    return im


clips = []
for i, (name, text) in enumerate(SCENES):
    img = FR / f"{i:02d}.png"
    (card(name) if name in ("title", "end") else captioned(SHOTS / f"{name}.png", text)).save(img)
    spoken = text.replace("“", "").replace("”", "").replace("app.py", "app dot py").replace("STS-B", "S T S B")
    aiff = FR / f"{i:02d}.aiff"
    subprocess.run(["say", "-v", "Samantha", "-r", "175", "-o", str(aiff), spoken], check=True)
    dur = float(subprocess.check_output(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of",
                                         "csv=p=0", str(aiff)]).decode()) + 0.9
    clip = FR / f"{i:02d}.mp4"
    subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-loop", "1", "-i", str(img), "-i", str(aiff),
                    "-filter_complex",
                    f"[0:v]fps=30,format=yuv420p,fade=t=in:st=0:d=0.35,fade=t=out:st={dur - 0.35:.2f}:d=0.35[v];"
                    f"[1:a]adelay=300|300,apad,aformat=sample_rates=48000:channel_layouts=stereo[a]",
                    "-map", "[v]", "-map", "[a]", "-t", f"{dur:.2f}", "-c:v", "libx264", "-preset", "medium",
                    "-crf", "20", "-tune", "stillimage", "-c:a", "aac", "-b:a", "160k", str(clip)], check=True)
    clips.append(clip)
    print(f"{name}: {dur:.1f}s", flush=True)

(FR / "list.txt").write_text("".join(f"file '{c}'\n" for c in clips))
out = D / "demo.mp4"
subprocess.run(["ffmpeg", "-y", "-loglevel", "error", "-f", "concat", "-safe", "0", "-i", str(FR / "list.txt"),
                "-c", "copy", "-movflags", "+faststart", str(out)], check=True)
print("wrote", out)
