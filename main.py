"""Hand in the keyframes sheet for the Astral Age Sprint entry.

The video itself is made ahead of time by gen_video.py (same repository).
This program only copies the sheet that gen_video.py's output produced,
keyframes.jpg, to the output path the grader reads, and prints that path.
Standard library only.
"""

import os
import shutil


def entry_image_path():
    here = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.environ.get("MAKEFUN_OUTPUT_DIR", "/output")
    return os.path.join(here, "keyframes.jpg"), os.path.join(out_dir, "entry.png")


def main():
    source, target = entry_image_path()
    os.makedirs(os.path.dirname(target), exist_ok=True)
    shutil.copyfile(source, target)
    print(target)


if __name__ == "__main__":
    main()
