"""Download the compilations' starter music: sixteen public-domain tracks,
each pinned by size and SHA-256.

    python -m photosweep.fetch_music /app/music/starter

The tracks are FreePD's (freepd.com, every track released to the public
domain; the site has since closed), from its mirror at archive.org/details/freepd.
Each is tagged bright (events, months) or warm (on this day, years, people).
A file that does not match is refused, so a changed mirror never plays.
Standard library only, like fetch_model.py.
"""
import hashlib
import json
import os
import sys
import urllib.request

# (file, mood, size, sha256, url)
TRACKS = [
    ('Funshine.mp3', 'bright', 6756665, "b98b226927367a977377fe4f75d1cf59e4366ca2f444c2c7d23d13e7f506f532",
     'https://archive.org/download/freepd/upbeat/Funshine.mp3'),
    ('City Sunshine.mp3', 'bright', 7402093, "e05c1bd683174cff77d492b7ac77262ff4617f99f69d82564b66831cf48352d6",
     'https://archive.org/download/freepd/upbeat/City%20Sunshine.mp3'),
    ('Happy Whistling Ukulele.mp3', 'bright', 4932877, "ed4059c8fba8673d657e85175ff54eaa32cef9e43f688f164bef585e6e65cf15",
     'https://archive.org/download/freepd/upbeat/Happy%20Whistling%20Ukulele.mp3'),
    ('Ukulele Song.mp3', 'bright', 5547793, "ad54684b7dffd48dcc09c12a0093d375ea1edcaa418bad714d4f54b16a95c81d",
     'https://archive.org/download/freepd/upbeat/Ukulele%20Song.mp3'),
    ('Be Chillin.mp3', 'bright', 8104261, "1abaa9455ced505f10306b34d1fe569a43be28809ae39e62f422c69f312a74cb",
     'https://archive.org/download/freepd/upbeat/Be%20Chillin.mp3'),
    ('Pickled Pink.mp3', 'bright', 7164179, "3eacbde6e5322792cec71bc4942c4f7bff86f6b33e1836a1520db198c475b904",
     'https://archive.org/download/freepd/upbeat/Pickled%20Pink.mp3'),
    ('Sunny Rasta.mp3', 'bright', 5752381, "88e1a20549701be20204e98aedc1635a8f8acf7760bc561235c1f921a75b9d2c",
     'https://archive.org/download/freepd/world/Sunny%20Rasta.mp3'),
    ('Connecting Rainbows.mp3', 'bright', 4646578, "85f77462ba2ff846ed5bfa911a267f8a8ea0b2c579b58278a2bcef1e26efb81a",
     'https://archive.org/download/freepd/world/Connecting%20Rainbows.mp3'),
    ('Nostalgic Piano.mp3', 'warm', 7853453, "5d932737a07dc1f0fadc713d188a059964bc156371e1569f5a6267dc39547865",
     'https://archive.org/download/freepd/romantic/Nostalgic%20Piano.mp3'),
    ('Lovely Piano Song.mp3', 'warm', 3831480, "4c8e8fbda8f2e6cbfa22db6689faa4eb0fd1bb7f3163ade72aff37fdd0fb9388",
     'https://archive.org/download/freepd/romantic/Lovely%20Piano%20Song.mp3'),
    ('Shining Stars.mp3', 'warm', 5603148, "751697ea7b30ae698b9dfcf2540d777e2acd01cf4480a98fa3366f246da24d38",
     'https://archive.org/download/freepd/romantic/Shining%20Stars.mp3'),
    ('Romantic Inspiration.mp3', 'warm', 5989355, "5d96bd468d1edde0370c2a1d18e9fc5f6b8f208668a772537b7f145ddff8c445",
     'https://archive.org/download/freepd/romantic/Romantic%20Inspiration.mp3'),
    ('Champ de tournesol.mp3', 'warm', 4878533, "999bd6b98ffd4a74d6ad1ea1c068886c7e37f76210c202ab79ed52ce2d768fc8",
     'https://archive.org/download/freepd/romantic/Champ%20de%20tournesol.mp3'),
    ('Inspiration.mp3', 'warm', 5530068, "a254227da398809c79a0c753073a3a92c7341672abc92bb0166b6326e126f0b4",
     'https://archive.org/download/freepd/upbeat/Inspiration.mp3'),
    ('Relaxing Ballad.mp3', 'warm', 8486879, "b3be475ce26a71b61c0282f955bb53335ff146cf9712d8fab77f3c7a8defd6d3",
     'https://archive.org/download/freepd/upbeat/Relaxing%20Ballad.mp3'),
    ('Parhelion.mp3', 'warm', 6580797, "9c2536584010698503256576e755770b9e1c65deb3647bfbcd1c4d0a483c615b",
     'https://archive.org/download/freepd/romantic/Parhelion.mp3'),
]


def _ok(path, size, sha256):
    if not os.path.isfile(path) or os.path.getsize(path) != size:
        return False
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest() == sha256


def fetch(dest):
    os.makedirs(dest, exist_ok=True)
    got = 0
    for name, mood, size, sha256, url in TRACKS:
        path = os.path.join(dest, name)
        if _ok(path, size, sha256):
            continue
        tmp = path + ".part"
        req = urllib.request.Request(url, headers={"User-Agent": "photosweep-fetch-music"})
        with urllib.request.urlopen(req, timeout=120) as r, open(tmp, "wb") as f:
            while chunk := r.read(1 << 20):
                f.write(chunk)
        if not _ok(tmp, size, sha256):
            os.remove(tmp)
            raise SystemExit(f"{name} does not match its pinned size and SHA-256; refused")
        os.replace(tmp, path)
        got += 1
    with open(os.path.join(dest, "tracks.json"), "w", encoding="utf-8") as f:
        json.dump([{"file": n, "mood": m} for n, m, *_ in TRACKS], f, indent=1)
    print(f"{dest}: {len(TRACKS)} tracks verified, {got} fetched")


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit(__doc__)
    fetch(sys.argv[1])
