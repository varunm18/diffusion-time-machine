# Iconic places: old photos found outside MegaScenes (2026-11-30)

Places famous for a century of visible change that our model never trained on have almost no dated old photos inside
their MegaScenes categories: their historical photos sit in other Commons categories (earlier names, "History of X",
by-decade categories, the site before construction) or in categories nobody would think of (ferries, trams, press
agencies). This folder harvests those photos for nine places and checks which of them actually show the place.

Nothing here has been posed and nothing is committed.

## How it was built (code in `scripts/iconic/`)

1. **Sources** (`places.py`, `sources.py`). Per place, a list of Commons categories (the scene's own category, former
   names, history, by-decade and by-year trees, postcards, buildings that stood on the site), each walked to a set
   depth, plus full-text searches of file pages for the place's names (e.g. `"Industrial Promotion Hall"`,
   `原爆ドーム`, `"Fort Macquarie"`). Interiors, artworks, maps, people, signs, other monuments and later years are not
   followed (`walk.csv` lists every category visited or skipped, and why; `notes.md` summarizes the sources).
2. **Metadata and dates** (`harvest.py`, `commons.py`). Files already in a MegaScenes scene with a census table reuse
   that row (MegaScenes' `raw_metadata.json` is the same Commons API output); every other file is fetched live
   (`prop=imageinfo`, `iiprop=extmetadata|commonmetadata|url|size|mime|timestamp`, 50 titles per call). All files are
   dated and typed by the repo's own code (`timemachine.megascenes.metadata.parse_page`,
   `timemachine.dating.pipeline.date_metadata_table`), with the harvested categories a file was found in passed as
   its subcategories. Result: `<scene_id>/files.parquet`, one row per file, with `in_megascenes` (file already in the
   scene, by `images_index.parquet`'s `image_name`, NFC, spaces to underscores) and `megascenes_scenes` (every scene
   holding it).
3. **Old photos** (`old_photos.py`). Raster files dated with `date_confidence >= 0.3` (so era categories such as
   "X in the 1920s" count) and `date_hi <= 1961` (by 1960; by 1973 for the Sydney Opera House), whose medium is
   `photo`, `postcard` (counted apart) or `unknown` without any artwork, map or document word in title, description
   or categories. Aerial and satellite views are left out. Photos from 1961 to 1990 are kept as a separate `late`
   era (Checkpoint Charlie only existed 1961-1990). Images: from the MegaScenes bucket when MegaScenes holds the file,
   otherwise Commons thumbnails at a standard width (960 px, or the largest standard width below a narrower original)
   in `<scene_id>/images/<pageid>.jpg`. Table: `<scene_id>/old_photos.parquet`.
4. **Matching** (`match.py`, GPU). As in `scripts/vet/build_pairs.py`: DINOv2-large (local snapshot), CLS token,
   cosine. Old photos against every modern photo (medium `photo`, `date_lo >= 2005`) posed in the scene's largest
   COLMAP model, fetched from the MegaScenes bucket (`<scene_id>/modern/`). Table: `<scene_id>/matches.parquet` (best
   three matches per old photo, and whether the old photo is already posed in the scene).
5. **Contact sheets** (`contact_sheet.py`): `<scene_id>/contact_main_NN.jpg` (old window) and `contact_late_NN.jpg`
   (1961-1990), each old photo next to its best modern match, sorted by similarity. Labels: year (or decade/range),
   similarity, `postcard`, `medium?` (medium unknown), `in MS` (already in the MegaScenes scene), `posed` (already
   registered in one of the scene's models).
6. **Summary** (`summarize.py`): `summary.csv`, merged with `manual_review.csv` (true views counted by eye on the
   contact sheets).

Run order: `sbatch slurm/iconic_cpu.sbatch` (harvest; `DOWNLOAD=0` to skip downloads), `old_photos.py`, then
`SCRIPT=scripts/iconic/run_match.sh ARGS="" sbatch slurm/vet_h200.sbatch` (match, sheets, summary).

## Results

| place | window | old outside MS | old inside MS | ≥0.6 | ≥0.5 | ≥0.4 | cards ≥0.6 | late ≥0.6 | true views | ≥0.6 outside MS | modern posed | recommendation |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Hiroshima Peace Memorial | <= 1960 | 197 | 10 | 5 | 9 | 21 | 0 | 3 | 38 | 2 | 303 | pose |
| Sydney Opera House | <= 1973 | 119 | 40 | 43 | 52 | 63 | 1 | 16 | 48 | 13 | 241 | pose |
| Potsdamer Platz | <= 1960 | 156 | 122 | 0 | 0 | 4 | 0 | 8 | 0 | 0 | 28 | skip |
| Coventry Cathedral | <= 1960 | 48 | 10 | 11 | 12 | 15 | 0 | 11 | 19 | 5 | 97 | pose |
| Stari Most | <= 1960 | 145 | 19 | 45 | 66 | 80 | 1 | 32 | 60 | 32 | 362 | pose |
| Avenue des Champs-Élysées | <= 1960 | 601 | 112 | 12 | 26 | 66 | 0 | 7 | 13 | 4 | 95 | maybe |
| Piccadilly Circus | <= 1960 | 60 | 36 | 38 | 50 | 57 | 2 | 61 | 63 | 21 | 474 | pose |
| Checkpoint Charlie | <= 1960 | 6 | 2 | 0 | 0 | 1 | 0 | 16 | 4 | 0 | 219 | skip |
| Taksim Square | <= 1960 | 40 | 9 | 1 | 4 | 5 | 0 | 0 | 8 | 1 | 88 | skip |

Old-window real photos by decade (`wide`: dated only to a range wider than 20 years):

| place | old_by_decade |
|---|---|
| Hiroshima Peace Memorial | 1890s:1 1900s:8 1910s:5 1920s:9 1930s:2 1940s:116 1950s:58 1960s:3 wide:5 |
| Sydney Opera House | 1840s:1 1850s:2 1860s:1 1870s:7 1880s:4 1890s:4 1900s:19 1910s:3 1920s:21 1930s:20 1940s:5 1950s:2 1960s:42 1970s:27 wide:1 |
| Potsdamer Platz | 1840s:2 1850s:1 1860s:1 1870s:3 1880s:4 1890s:8 1900s:15 1910s:16 1920s:42 1930s:83 1940s:63 1950s:37 1960s:1 wide:2 |
| Coventry Cathedral | 1880s:1 1890s:3 1910s:20 1940s:29 1950s:3 1960s:2 |
| Stari Most | 1880s:10 1890s:19 1900s:23 1910s:56 1920s:4 1930s:22 1940s:16 1950s:7 1960s:6 wide:1 |
| Avenue des Champs-Élysées | 1840s:5 1850s:4 1860s:4 1870s:8 1880s:12 1890s:51 1900s:36 1910s:167 1920s:154 1930s:219 1940s:31 1950s:4 1960s:1 wide:17 |
| Piccadilly Circus | 1850s:3 1860s:1 1870s:1 1890s:11 1900s:18 1910s:7 1920s:13 1930s:1 1940s:19 1950s:18 1960s:3 wide:1 |
| Checkpoint Charlie | 1860s:1 1880s:2 1890s:2 1940s:1 1950s:2 |
| Taksim Square | 1870s:1 1880s:2 1900s:7 1920s:10 1930s:19 1940s:6 1950s:2 wide:2 |

Columns: `old outside / inside MS` = old-window real photos (kinds `photo` and `unknown`) not in / already in the
MegaScenes scene; `≥0.6`, `≥0.5`, `≥0.4` = those whose best DINOv2 match to a modern posed photo reaches that
similarity (`≥0.6 outside MS`: those not in MegaScenes); `cards ≥0.6` = postcards at 0.6; `late ≥0.6` = 1961-1990
photos at 0.6; `true views` = old-window images (photos and postcards) that clearly show the part of the place the
modern model covers, counted by eye on the contact sheets (`manual_review.csv` also says how far down each place's
sheets were checked, and why). `modern posed` = modern photos posed in the scene's largest model. `summary.csv` has more columns (by decade, already posed,
held by training scenes, ...).

## Recommendation

Roughly 15 well-matched old views are needed to be worth posing. Judged by the true views counted by eye (the
similarity counts alone mislead, see below):

| place | verdict | why |
|---|---|---|
| Stari Most | **pose** | ~60 true views 1883-1936 (about 30 of the bridge itself, 30 of the old town right around it), almost all outside MegaScenes and not posed; 45 at ≥0.6. Bridge destroyed 1993 and rebuilt 2004, so the old views show the original. |
| Piccadilly Circus | **pose** | ~63 true views 1891-1960 (illuminated signs, Eros, London Pavilion, County Fire Office); 38 at ≥0.6, 31 of them not posed yet; 36 old photos already in MegaScenes. 61 more 1961-1990 photos match at ≥0.6. |
| Sydney Opera House | **pose** | ~48 true views of the building under construction (1962-1972) and new (1973); 43 at ≥0.6, 38 not posed yet. Most are 1968-1973 slides already in the MegaScenes scene but unposed. Nothing usable of the site before 1959 (Fort Macquarie tram depot): only distant harbor views. |
| Hiroshima Peace Memorial | **pose (by eye)** | ~38 true views: 18 postcards of the intact hall (1914-1938) and 20 photos of the ruin (1945-1959), almost all outside MegaScenes. Only 5 reach 0.6: the change is too large for DINOv2. Posing the intact hall against today's ruin will be hard. |
| Coventry Cathedral | **pose, weaker** | ~19 true views, mostly 1940-1960 photos of the bombed church's ruins (several already posed) and 1890s views of the spire; the ruins then look much like today's, apart from the rubble. Almost no view of the intact church before November 1940. |
| Avenue des Champs-Élysées | maybe | The largest model is the view down the avenue from the top of the Arc de Triomphe; ~13 old photos from the Arc match it. Dozens of street-level avenue views exist but the model has no street-level coverage. 26 old photos also belong to the Arc de Triomphe scene, a training place. |
| Checkpoint Charlie | skip (≤1960); pose if 1961-1990 counts | ~4 views of the corner before 1961. 1961-1990: ~30 true views of the checkpoint on the first sheet, 46 at ≥0.5, but 133 of those 192 photos are already in the MegaScenes scene: MegaScenes holds the checkpoint era, the 1960 window hid it. |
| Taksim Square | skip | ~8 true views (Republic Monument 1928-1935, a 1920s tram); most "old photos" are newspaper portraits, crowds and football teams. |
| Potsdamer Platz | skip | No old photo matches (best 0.43): the largest model (30 images) is the Berlin Wall segment exhibit, and nothing of the pre-war square survives. Many old views of the square exist (Columbushaus, Haus Vaterland, the 1924 traffic tower) but would need a new reconstruction and still share little structure with today. Its 8 "late" matches are 1985-88 photos of the graffiti-covered Wall matched by appearance to the relocated Wall segments. |

Contact sheets: `<scene_id>/contact_main_01.jpg` (best matches first) for each place; `contact_late_01.jpg` for
1961-1990 (see Checkpoint Charlie's).

## Things to know before posing

- **DINOv2 at 0.6 undercounts the places that changed most.** It was calibrated on places that look the same today.
  The intact 1915-1933 Hiroshima hall and the 1945-1955 ruin score 0.3-0.6 against today's dome although they
  clearly show it, and so do distant harbor views of the Opera House under construction. Use the counts by eye.
- **Some modern "matches" are photos of an info board that reproduces the old photo** (Hiroshima). Such pairs score
  high for the wrong reason.
- **Many matched old photos are already in the MegaScenes scene, and a few are already posed** (Sydney's 1968-1973
  slides, Piccadilly's 1940s-50s color photos, Coventry's ruins). The sheets mark them `in MS` and `posed`.
- **Leakage check:** none of the nine places is a training place (ms1/ms2 lists), but 26 old Champs-Élysées photos
  also belong to the Arc de Triomphe de l'Étoile scene, which ms2 trained on, and avenue views often show the Arc
  (`old_in_training_scenes` in `summary.csv`). Stari Most's 4 and Potsdamer Platz's 4 are other subjects
  (the Višegrad bridge; the Brandenburg Gate and Berlin Cathedral) caught by the searches.
- **Dating.** Dates come from the repo's pipeline unchanged. Kind `unknown` (no medium word anywhere) is mostly real
  photos, but also newspaper clippings, documents and one painting (Taksim). A few dates are wrong (a Piccadilly stereo
  card dated 1859 shows 1910s-30s Bovril signs); some are only bounds ("before 1946"; flagged `loosely_dated`, no
  decade). Confidence threshold 0.3 admits era categories ("X in the 1920s").
- **Potsdamer Platz census bug:** `data/tables/poses/216030.parquet` is empty although the bucket has 6 models; the
  match rebuilt them into `216030/poses.parquet` (the census table is untouched). Its largest model has 30 images.
- **Metadata age:** files already in a processed MegaScenes scene use MegaScenes' 2023-24 copy of the Commons metadata;
  the rest were fetched on 2026-11-30.
- **Wikimedia limits:** with the generic User-Agent the API allows about 10 calls per minute, so a full re-harvest
  takes about an hour. upload.wikimedia.org answers HTTP 429 to python-requests even at one request per 15 s but serves
  curl (HTTP/2) with the same User-Agent, so thumbnails are fetched with curl, one at a time, every 6 s. Only standard
  thumbnail widths are requested (960 px instead of 1024; Wikimedia throttles other widths and original files).

