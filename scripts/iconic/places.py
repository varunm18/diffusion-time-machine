"""The iconic places to harvest: their MegaScenes scene, and the Commons categories and searches to harvest.

Each place lists category sources (the place's own category for comparison with MegaScenes, then history, former
names, by-decade/by-year, postcards, buildings that stood on the site) and full-text searches for its names (all
file pages mentioning the place, whatever their category; dating then keeps the old ones). ``reason`` strings end up
in the place's ``notes.md``. ``main_until`` is the last year of the "old" window the summary counts (1960, or 1973
for the Sydney Opera House's construction years).
"""
from __future__ import annotations

from dataclasses import dataclass, field

from sources import CategorySource as Cat
from sources import SearchSource as Search

OLD_YEAR = r"\b(?:1[6-8]\d\d|19[0-8]\d)|\b1990\b"   # subcategories with a year (or decade) from 1600 to 1990
BITMAP = " filetype:bitmap"   # appended to every search: photos and scans, not PDFs/SVGs/video


@dataclass(frozen=True)
class Place:
    scene_id: int
    scene: str                       # MegaScenes scene name (a Commons category)
    label: str                       # short human name
    categories: list[Cat]
    searches: list[Search]
    skip: str | None = None          # subcategories of this place never followed (regex)
    main_until: int = 1960
    notes: str = ""                  # anything worth knowing about the place's history on Commons
    extra_scenes: list[str] = field(default_factory=list)  # other MegaScenes scenes showing the same place


PLACES: list[Place] = [
    Place(
        160281, "Hiroshima_Peace_Memorial_(Genbaku_Dome)", "Hiroshima Peace Memorial",
        categories=[
            Cat("Hiroshima Peace Memorial (Genbaku Dome)", 2, "the scene's own category (for the MegaScenes comparison)"),
            Cat("Hiroshima Prefectural Industrial Promotion Hall", 1, "the building under its pre-1945 name"),
            Cat("Black and white photographs of Hiroshima Peace Memorial", 1, "mostly 1945-1950s photos of the ruin"),
            Cat("Restoration of Hiroshima Peace Memorial (Genbaku Dome)", 1, "conservation works (1967 onward)"),
            Cat("Hiroshima in ruins", 0, "1945 photos of the destroyed city; many show the dome (own files only, "
                "its subcategories are other buildings)"),
            Cat("Photographs of Hiroshima in 1955 by Chugoku Bureau of Telecommunications", 0,
                "1955 views of the city around the Peace Park"),
            Cat("Aioi Bridge", 1, "the T-shaped bridge next to the dome; old views of it usually show the dome"),
            Cat("Atomic bombing of Hiroshima", 0, "1945 photos (own files only)"),
            Cat("US National Archives series: Photographs of Atomic Bomb Damage to Hiroshima and Nagasaki, "
                "compiled 08/1945 - 08/1945", 0, "1945 damage survey photos"),
            Cat("Hiroshima by decade", 2, "the city before 1970, by decade", only=OLD_YEAR),
        ],
        searches=[Search(q + BITMAP, "file pages naming the building") for q in (
            '"Genbaku"', '原爆ドーム', '"Atomic Bomb Dome"', '"A-Bomb Dome"', '"Industrial Promotion Hall"',
            '産業奨励館', '物産陳列館', '商品陳列所')],
        skip=r"Memorial Tower to the Mobilized|Monument for staffers|Monument to Tamiki Hara|Casualties|Enola Gay|"
             r"B-29|Little Boy|Tinian|Atomic cloud",
        notes="Built 1915 as the Hiroshima Prefectural Commercial Exhibition Hall (物産陳列館), renamed 商品陳列所 (1921) "
              "and Industrial Promotion Hall (産業奨励館, 1933); gutted by the atomic bomb on 6 August 1945.",
    ),
    Place(
        102311, "Sydney_Opera_House", "Sydney Opera House",
        categories=[
            Cat("Sydney Opera House", 1, "the scene's own category (for the MegaScenes comparison)"),
            Cat("Sydney Opera House under construction", 2, "construction 1959-1973"),
            Cat("Sydney Opera House by decade", 2, "1960s-1980s", only=OLD_YEAR),
            Cat("Sydney Opera House by year", 1, "1966-1990", only=OLD_YEAR),
            Cat("Black and white photographs of the Sydney Opera House", 0, "older photos"),
            Cat("Bennelong Point", 0, "the site (own files)"),
            Cat("History of Bennelong Point", 3, "the site by decade, 1820s-1980s",
                only=OLD_YEAR + r"|by decade"),
            Cat("History of Bennelong Point, Sydney", 3, "the site by year and century, to 1990",
                only=OLD_YEAR + r"|by year|by century|\d\dth century"),
            Cat("Fort Macquarie", 0, "the fort (1821-1901) and the Fort Macquarie tram depot (1902-1958) that stood "
                "on the site"),
        ],
        searches=[Search(q + BITMAP, r) for q, r in (
            ('"Sydney Opera House"', "file pages naming the building"),
            ('"Bennelong Point"', "file pages naming the site"),
            ('"Fort Macquarie"', "the fort and tram depot on the site"))],
        skip=r"at night|Events at|Grand Organ|Opera Bar|Tribune Tower|Western Broadwalk|Bennelong building",
        main_until=1973,
        notes="Built 1959-1973 on Bennelong Point, where Fort Macquarie (1821) and then the Fort Macquarie tram depot "
              "(1902-1958) stood. Old window extended to 1973 to cover the construction years.",
    ),
    Place(
        216030, "Potsdamer_Platz_(Berlin)", "Potsdamer Platz",
        categories=[
            Cat("Potsdamer Platz (Berlin)", 1, "the scene's own category, incl. Berlin-Mitte and Berlin-Tiergarten "
                "halves", skip=r"demonstration|Buildings at Potsdamer Platz"),
            Cat("History of Potsdamer Platz", 2, "the square by decade (1860s-1980s), postcards, Willy Pragher's "
                "photos (1950s-60s)", skip=r"in the 199|in the 20|in 199|in 20|construction"),
            Cat("Postcards of Potsdamer Platz (Berlin)", 0, "postcards (mostly 1900-1940)"),
            Cat("Verkehrsturm am Potsdamer Platz", 0, "the 1924 traffic-light tower in the middle of the square"),
            Cat("Haus Vaterland", 0, "the Haus Vaterland (1912-1976) on the square"),
            Cat("Columbushaus (Berlin)", 0, "the Columbushaus (1932-1957) on the square"),
            Cat("Potsdamer Bahnhof (Berlin)", 1, "the station building on the square (demolished)"),
            Cat("Hotel Esplanade (Berlin)", 0, "the hotel on the square; old views of it show the square"),
        ],
        searches=[Search('"Potsdamer Platz"' + BITMAP, "file pages naming the square")],
        notes="Europe's busiest traffic square in the 1920s-30s; destroyed in 1945, a no man's land at the Berlin Wall "
              "1961-1989, rebuilt in the 1990s. There is no MegaScenes scene 'Potsdamer_Platz_(Berlin-Mitte)' "
              "(it is only a Commons subcategory); this scene's largest COLMAP model has 34 images.",
        extra_scenes=["Verkehrsturm_am_Potsdamer_Platz", "Potsdamer_Platz_Arkaden"],
    ),
    Place(
        27953, "Coventry_Cathedral", "Coventry Cathedral",
        categories=[
            Cat("Coventry Cathedral", 1, "the scene's own category (for the MegaScenes comparison)",
                skip=r"Great West Window|Crosses of Nails|Knife Angel|Epstein"),
            Cat("Coventry Cathedral (before 14 November 1940)", 1, "St Michael's before the Blitz"),
            Cat("Black and white photographs of Coventry Cathedral", 0, "older photos"),
            Cat("Coventry Cathedral Ruins", 0, "the bombed old cathedral, 1940 onward (own files; its subcategories "
                "are sculptures)"),
            Cat("Spire of Coventry Cathedral", 0, "the surviving spire"),
            Cat("Coventry Blitz", 1, "the November 1940 bombing"),
            Cat("Coventry by decade", 2, "the city before 2000, by decade", only=OLD_YEAR),
        ],
        searches=[Search(q + BITMAP, r) for q, r in (
            ('"Coventry Cathedral"', "file pages naming the cathedral"),
            ('"Coventry" blitz', "the 1940 bombing"))],
        notes="St Michael's (the old cathedral) was bombed on 14 November 1940; its ruins and spire stand next to the "
              "new cathedral (1956-1962). The ruins are also their own MegaScenes scene (Coventry_Cathedral_Ruins).",
        extra_scenes=["Coventry_Cathedral_Ruins"],
    ),
    Place(
        537, "Stari_Most", "Stari Most",
        categories=[
            Cat("Stari Most", 1, "the scene's own category (for the MegaScenes comparison)",
                skip=r"diving|at night|Views from|Halebija|Herceguša|Tara Kula|Commemoration|Museum"),
            Cat("Stari Most by decade", 2, "the bridge by decade (1910s-1970s)", only=OLD_YEAR),
            Cat("Stari Most by year", 1, "the bridge by year (1912; the rest are 2004 onward)", only=OLD_YEAR),
            Cat("Historical images of Stari Most", 0, "old photos and prints"),
            Cat("Stari Most reconstruction", 0, "the 1990s-2004 reconstruction"),
            Cat("History of Mostar", 1, "the city's history"),
            Cat("Mostar by decade", 2, "the city before 2000, by decade", only=OLD_YEAR),
        ],
        searches=[Search(q + BITMAP, "file pages naming the bridge") for q in (
            '"Stari Most"', '"Old Bridge" Mostar', '"Mostar" bridge', '"Mostar" Brücke')],
        notes="Ottoman bridge (1566), destroyed by shelling on 9 November 1993, rebuilt 2001-2004 with the original "
              "techniques.",
    ),
    Place(
        260900, "Avenue_des_Champs-Élysées_(Paris)", "Avenue des Champs-Élysées",
        categories=[
            Cat("Avenue des Champs-Élysées (Paris)", 1, "the scene's own category (for the MegaScenes comparison)",
                skip=r"Place de la Concorde|Place Charles-de-Gaulle|Jardins des|Buildings on|metro|RATP|Things named|"
                     r"Appartement|Tunnel|Place Clemenceau|Rond-point|Arcades|Giuseppe De Nittis"),
            Cat("Avenue des Champs-Élysées by decade", 2, "the avenue by decade (1770s onward)", only=OLD_YEAR),
            Cat("Historical images of the Avenue des Champs-Élysées", 1, "old photos and prints"),
            Cat("Photographs of Avenue des Champs-Élysées (Paris, 8e) in Musée Carnavalet", 1,
                "old photos held by the Musée Carnavalet"),
            Cat("Events on Avenue des Champs-Élysées", 2, "parades held on the avenue (1919 victory parade, 1944 "
                "liberation, ...); only years before 2000", only=OLD_YEAR),
            Cat("Vehicles on avenue des Champs-Élysées", 1, "traffic photos"),
        ],
        searches=[Search(q + BITMAP, r) for q, r in (
            ('"avenue des Champs-Élysées"', "file pages naming the avenue"),
            ('"Champs-Élysées" Rol', "Agence Rol press photos (1904-1937) on Gallica"),
            ('"Champs-Élysées" Meurisse', "Agence Meurisse press photos (1909-1937) on Gallica"),
            ('"Champs-Élysées" Atget', "Eugène Atget's photos"),
            ('"Champs-Élysées" Bundesarchiv', "German Federal Archives photos (1940-1944)"),
            ('"Champs-Élysées" "Library of Congress"', "Library of Congress photos"))],
        notes="Paris's main avenue; the change is in traffic, shopfronts, trees and street furniture rather than in "
              "the street's shape.",
    ),
    Place(
        261113, "Piccadilly_Circus", "Piccadilly Circus",
        categories=[
            Cat("Piccadilly Circus", 1, "the scene's own category (for the MegaScenes comparison)",
                skip=r"tube station|Criterion|Three Graces|Horses of Helios|Lillywhites|at night|in snow"),
            Cat("Piccadilly Circus by decade", 2, "the circus by decade (1930s onward)", only=OLD_YEAR),
            Cat("Piccadilly Circus by year", 2, "the circus by year", only=OLD_YEAR),
            Cat("Piccadilly Circus before 1940", 0, "old photos and postcards"),
            Cat("London Pavilion", 0, "the London Pavilion on the circus"),
            Cat("County Fire Office", 0, "the County Fire Office on the circus (rebuilt 1924-27)"),
        ],
        searches=[Search('"Piccadilly Circus"' + BITMAP, "file pages naming the circus")],
        notes="Rebuilt piecemeal since the 1880s (Shaftesbury Avenue 1886, Eros 1893, illuminated signs from 1908, "
              "County Fire Office rebuilt 1927, Eros moved 1980s); traffic and the signs changed most.",
    ),
    Place(
        261065, "Checkpoint_Charlie", "Checkpoint Charlie",
        categories=[
            Cat("Checkpoint Charlie", 2, "the scene's own category; includes the 1961-1989 checkpoint and the 1990 "
                "demolition", skip=r"memorial|PRISM|U-Bahnhof|Friedrichstraße 207"),
            Cat("Friedrichstraße (Berlin-Kreuzberg)", 0, "the street the checkpoint stood on (own files)"),
        ],
        searches=[Search(q + BITMAP, r) for q, r in (
            ('"Checkpoint Charlie"', "file pages naming the checkpoint"),
            ('"Friedrichstraße" Zimmerstraße', "the street corner before and after the checkpoint"),
            ('"Friedrichstrasse" Zimmerstrasse', "same, spelled with ss"))],
        notes="The crossing only existed 1961-1990: before 1961 the site is an ordinary corner of Friedrichstraße and "
              "Zimmerstraße, so photos dated by 1960 are rare and show a different-looking street.",
    ),
    Place(
        216345, "Taksim_Square", "Taksim Square",
        categories=[
            Cat("Taksim Square", 1, "the scene's own category (for the MegaScenes comparison)",
                skip=r"Hagia Triada|Taksim Mosque|M2|Miniatürk|Marmara|Armenian|Ceylan|protests"),
            Cat("Taksim Square by decade", 1, "the square by decade (1930s onward)", only=OLD_YEAR),
            Cat("History of Taksim Square", 0, "old photos"),
            Cat("Taksim Square on postcards", 0, "postcards"),
            Cat("Monument of the Republic, Istanbul", 0, "the 1928 monument in the middle of the square"),
            Cat("Taksim Military Barracks", 0, "the barracks (demolished 1940) where Gezi Park is now"),
            Cat("Taksim Maksemi", 1, "the 1732 water distribution building on the square"),
            Cat("Taksim Gezi Park", 0, "the park next to the square (own files)"),
        ],
        searches=[Search('"Taksim"' + BITMAP, "file pages naming Taksim")],
        notes="The square took its shape around the Monument of the Republic (1928) and Gezi Park (1940s, on the site "
              "of the barracks); the Atatürk Cultural Center (1969, rebuilt 2021) and the Taksim Mosque (2021) "
              "changed it since.",
    ),
]

BY_ID = {p.scene_id: p for p in PLACES}
