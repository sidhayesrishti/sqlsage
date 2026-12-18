"""Create the Chinook sample database used in the docs, demos and tests.

    python examples/setup_chinook.py                 # download the real Chinook DB
    python examples/setup_chinook.py --synthetic     # build an offline look-alike
    python examples/setup_chinook.py -o some/path.db --force

The real database (a digital music store: artists, albums, tracks, customers,
invoices, ...) is downloaded from the lerocha/chinook-database GitHub release
and checked to be a SQLite file with the expected tables. If the download
fails (offline machine, proxy) the script falls back to ``--synthetic``: a
deterministic database with the *same schema* (11 tables, same columns and
keys) filled with generated rows. The synthetic data is fake but realistic in
shape, so every demo question still works; only exact answers differ.
"""

from __future__ import annotations

import argparse
import random
import shutil
import sqlite3
import sys
import tempfile
from datetime import date, timedelta
from pathlib import Path

import httpx

CHINOOK_URL = (
    "https://github.com/lerocha/chinook-database/releases/download/v1.4.5/Chinook_Sqlite.sqlite"
)
DEFAULT_OUTPUT = Path(__file__).resolve().parent / "chinook.db"
EXPECTED_TABLES = {
    "Album", "Artist", "Customer", "Employee", "Genre", "Invoice",
    "InvoiceLine", "MediaType", "Playlist", "PlaylistTrack", "Track",
}  # fmt: skip

SCHEMA = """
CREATE TABLE Artist (
    ArtistId INTEGER NOT NULL PRIMARY KEY,
    Name NVARCHAR(120)
);
CREATE TABLE Album (
    AlbumId INTEGER NOT NULL PRIMARY KEY,
    Title NVARCHAR(160) NOT NULL,
    ArtistId INTEGER NOT NULL REFERENCES Artist (ArtistId)
);
CREATE TABLE Genre (
    GenreId INTEGER NOT NULL PRIMARY KEY,
    Name NVARCHAR(120)
);
CREATE TABLE MediaType (
    MediaTypeId INTEGER NOT NULL PRIMARY KEY,
    Name NVARCHAR(120)
);
CREATE TABLE Track (
    TrackId INTEGER NOT NULL PRIMARY KEY,
    Name NVARCHAR(200) NOT NULL,
    AlbumId INTEGER REFERENCES Album (AlbumId),
    MediaTypeId INTEGER NOT NULL REFERENCES MediaType (MediaTypeId),
    GenreId INTEGER REFERENCES Genre (GenreId),
    Composer NVARCHAR(220),
    Milliseconds INTEGER NOT NULL,
    Bytes INTEGER,
    UnitPrice NUMERIC(10,2) NOT NULL
);
CREATE TABLE Employee (
    EmployeeId INTEGER NOT NULL PRIMARY KEY,
    LastName NVARCHAR(20) NOT NULL,
    FirstName NVARCHAR(20) NOT NULL,
    Title NVARCHAR(30),
    ReportsTo INTEGER REFERENCES Employee (EmployeeId),
    BirthDate DATETIME,
    HireDate DATETIME,
    Address NVARCHAR(70),
    City NVARCHAR(40),
    State NVARCHAR(40),
    Country NVARCHAR(40),
    PostalCode NVARCHAR(10),
    Phone NVARCHAR(24),
    Fax NVARCHAR(24),
    Email NVARCHAR(60)
);
CREATE TABLE Customer (
    CustomerId INTEGER NOT NULL PRIMARY KEY,
    FirstName NVARCHAR(40) NOT NULL,
    LastName NVARCHAR(20) NOT NULL,
    Company NVARCHAR(80),
    Address NVARCHAR(70),
    City NVARCHAR(40),
    State NVARCHAR(40),
    Country NVARCHAR(40),
    PostalCode NVARCHAR(10),
    Phone NVARCHAR(24),
    Fax NVARCHAR(24),
    Email NVARCHAR(60) NOT NULL,
    SupportRepId INTEGER REFERENCES Employee (EmployeeId)
);
CREATE TABLE Invoice (
    InvoiceId INTEGER NOT NULL PRIMARY KEY,
    CustomerId INTEGER NOT NULL REFERENCES Customer (CustomerId),
    InvoiceDate DATETIME NOT NULL,
    BillingAddress NVARCHAR(70),
    BillingCity NVARCHAR(40),
    BillingState NVARCHAR(40),
    BillingCountry NVARCHAR(40),
    BillingPostalCode NVARCHAR(10),
    Total NUMERIC(10,2) NOT NULL
);
CREATE TABLE InvoiceLine (
    InvoiceLineId INTEGER NOT NULL PRIMARY KEY,
    InvoiceId INTEGER NOT NULL REFERENCES Invoice (InvoiceId),
    TrackId INTEGER NOT NULL REFERENCES Track (TrackId),
    UnitPrice NUMERIC(10,2) NOT NULL,
    Quantity INTEGER NOT NULL
);
CREATE TABLE Playlist (
    PlaylistId INTEGER NOT NULL PRIMARY KEY,
    Name NVARCHAR(120)
);
CREATE TABLE PlaylistTrack (
    PlaylistId INTEGER NOT NULL REFERENCES Playlist (PlaylistId),
    TrackId INTEGER NOT NULL REFERENCES Track (TrackId),
    PRIMARY KEY (PlaylistId, TrackId)
);
"""

GENRES = [
    "Rock", "Jazz", "Metal", "Alternative & Punk", "Rock And Roll", "Blues", "Latin", "Reggae",
    "Pop", "Soundtrack", "Bossa Nova", "Easy Listening", "Heavy Metal", "R&B/Soul",
    "Electronica/Dance", "World", "Hip Hop/Rap", "Science Fiction", "TV Shows",
    "Sci Fi & Fantasy", "Drama", "Comedy", "Alternative", "Classical", "Opera",
]  # fmt: skip
MEDIA_TYPES = [
    "MPEG audio file", "Protected AAC audio file", "Protected MPEG-4 video file",
    "Purchased AAC audio file", "AAC audio file",
]  # fmt: skip
PLAYLISTS = [
    "Music", "Movies", "TV Shows", "Audiobooks", "90's Music", "Classical", "Grunge",
    "Brazilian Music", "Heavy Metal Classic", "On-The-Go", "Road Trip", "Chill Out",
]  # fmt: skip
ADJECTIVES = [
    "Velvet", "Electric", "Silent", "Golden", "Crimson", "Midnight", "Wild", "Neon", "Iron",
    "Blue", "Broken", "Lunar", "Savage", "Hollow", "Radiant", "Frozen", "Burning", "Distant",
]  # fmt: skip
NOUNS = [
    "Foxes", "Echoes", "Rivers", "Machines", "Pilots", "Saints", "Wolves", "Lanterns",
    "Strangers", "Satellites", "Orchids", "Ghosts", "Monarchs", "Tides", "Engines", "Ravens",
]  # fmt: skip
TITLE_WORDS = [
    "Love", "Night", "Fire", "Road", "Dream", "Heart", "Rain", "City", "Light", "Shadow",
    "Summer", "Stone", "Highway", "Paradise", "Thunder", "Ocean", "Glass", "Gold", "Storm",
]  # fmt: skip
FIRST_NAMES = [
    "Luis", "Leonie", "François", "Bjørn", "František", "Helena", "Astrid", "Daan", "Kara",
    "Eduardo", "Alexandre", "Roberto", "Fernanda", "Mark", "Jennifer", "Frank", "Jack",
    "Michelle", "Tim", "Dan", "Kathy", "Heather", "John", "Robert", "Victor", "Richard",
    "Patrick", "Julia", "Martha", "Aaron", "Ellie", "João", "Madalena", "Hannah", "Camille",
    "Dominique", "Marc", "Wyatt", "Isabelle", "Terhi", "Ladislav", "Hugh", "Lucas", "Johannes",
    "Stanisław", "Enrique", "Joakim", "Emma", "Phil", "Steve", "Mark", "Diego", "Luís",
    "Manoj", "Puja", "Niklas", "Sofia", "Ahmed", "Mei",
]  # fmt: skip
LAST_NAMES = [
    "Gonçalves", "Köhler", "Tremblay", "Hansen", "Wichterlová", "Holý", "Mitchell", "Peeters",
    "Nielsen", "Martins", "Rocha", "Almeida", "Ramos", "Philips", "Peterson", "Harris",
    "Smith", "Brooks", "Goyer", "Miller", "Chase", "Gordon", "Ralston", "Stevens", "Cunningham",
    "Lopez", "Murray", "Barnett", "Silk", "Mitchell", "Fernandes", "Sampaio", "Schneider",
    "Dubois", "Lefebvre", "Girard", "Mercier", "Hämäläinen", "Kovács", "O'Reilly", "Gruber",
    "Zimmermann", "Wójcik", "Muñoz", "Johansson", "Jones", "Taylor", "Srivastava", "Pareek",
]  # fmt: skip
COUNTRY_CITIES = [
    ("USA", ["New York", "Chicago", "Seattle", "Boston", "Austin", "Orlando", "Reno",
             "Salt Lake City", "Tucson", "Fort Worth", "Madison", "Cupertino", "Redmond"]),
    ("Canada", ["Montréal", "Toronto", "Vancouver", "Edmonton", "Halifax", "Winnipeg",
                "Ottawa", "Yellowknife"]),
    ("France", ["Paris", "Lyon", "Bordeaux", "Dijon", "Marseille"]),
    ("Brazil", ["São Paulo", "Rio de Janeiro", "Brasília", "São José dos Campos"]),
    ("Germany", ["Berlin", "Frankfurt", "Stuttgart"]),
    ("United Kingdom", ["London", "Edinburgh"]),
    ("Portugal", ["Lisbon", "Porto"]),
    ("Czech Republic", ["Prague"]),
    ("India", ["Delhi", "Bangalore"]),
    ("Argentina", ["Buenos Aires"]), ("Australia", ["Sidney"]), ("Austria", ["Vienne"]),
    ("Belgium", ["Brussels"]), ("Chile", ["Santiago"]), ("Denmark", ["Copenhagen"]),
    ("Finland", ["Helsinki"]), ("Hungary", ["Budapest"]), ("Ireland", ["Dublin"]),
    ("Italy", ["Rome"]), ("Netherlands", ["Amsterdam"]), ("Norway", ["Oslo"]),
    ("Poland", ["Warsaw"]), ("Spain", ["Madrid"]), ("Sweden", ["Stockholm"]),
]  # fmt: skip
#: Customers per country, mirroring the original's distribution (59 total).
COUNTRY_WEIGHTS = {"USA": 13, "Canada": 8, "France": 5, "Brazil": 5, "Germany": 4,
                   "United Kingdom": 3, "Portugal": 2, "Czech Republic": 2, "India": 2}  # fmt: skip


def _is_chinook(path: Path) -> bool:
    try:
        with path.open("rb") as fh:
            if fh.read(16) != b"SQLite format 3\x00":
                return False
        conn = sqlite3.connect(f"{path.resolve().as_uri()}?mode=ro", uri=True)
        try:
            names = {
                r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
        finally:
            conn.close()
    except (OSError, sqlite3.Error):
        return False
    return names >= EXPECTED_TABLES


def download_chinook(output: Path, *, url: str = CHINOOK_URL, timeout: float = 60.0) -> None:
    """Download to a temp file, verify, then move into place."""
    with tempfile.TemporaryDirectory() as tmp:
        target = Path(tmp) / "chinook.sqlite"
        # httpx verifies TLS against certifi's CA bundle, which avoids broken
        # system certificate stores (common with conda Pythons on Windows).
        with (
            httpx.stream("GET", url, follow_redirects=True, timeout=timeout) as response,
            target.open("wb") as fh,
        ):
            response.raise_for_status()
            for chunk in response.iter_bytes():
                fh.write(chunk)
        if not _is_chinook(target):
            raise ValueError(f"Downloaded file from {url} is not the Chinook SQLite database")
        output.parent.mkdir(parents=True, exist_ok=True)
        shutil.move(str(target), output)


def create_synthetic_chinook(output: Path, *, seed: int = 42) -> None:
    """Build a deterministic Chinook-shaped database (same schema, generated rows)."""
    rng = random.Random(seed)
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        output.unlink()
    conn = sqlite3.connect(output)
    try:
        conn.executescript(SCHEMA)
        _populate(conn, rng)
        conn.commit()
    finally:
        conn.close()


def _populate(conn: sqlite3.Connection, rng: random.Random) -> None:
    conn.executemany("INSERT INTO Genre VALUES (?, ?)", list(enumerate(GENRES, 1)))
    conn.executemany("INSERT INTO MediaType VALUES (?, ?)", list(enumerate(MEDIA_TYPES, 1)))
    conn.executemany("INSERT INTO Playlist VALUES (?, ?)", list(enumerate(PLAYLISTS, 1)))

    artists = sorted({f"The {rng.choice(ADJECTIVES)} {rng.choice(NOUNS)}" for _ in range(90)})[:60]
    conn.executemany("INSERT INTO Artist VALUES (?, ?)", list(enumerate(artists, 1)))

    albums = []
    for album_id in range(1, 121):
        title = " ".join(rng.sample(TITLE_WORDS, rng.choice([1, 2, 3])))
        albums.append((album_id, title, rng.randint(1, len(artists))))
    conn.executemany("INSERT INTO Album VALUES (?, ?, ?)", albums)

    tracks = []
    track_id = 0
    composers = [f"{rng.choice(FIRST_NAMES)} {rng.choice(LAST_NAMES)}" for _ in range(40)]
    for album_id, _title, _artist in albums:
        genre = rng.choices(range(1, len(GENRES) + 1), weights=[30, 12, 10, 8, 2, 5, 9, 2, 6,
                            2, 2, 1, 3, 3, 2, 1, 2, 1, 3, 1, 2, 1, 2, 5, 1])[0]  # fmt: skip
        media = 1 if rng.random() < 0.8 else rng.randint(2, 5)
        for _ in range(rng.randint(5, 14)):
            track_id += 1
            ms = (
                rng.randint(120_000, 420_000)
                if genre not in (19, 20, 21, 22)
                else rng.randint(1_200_000, 2_900_000)
            )
            price = 1.99 if media == 3 else 0.99
            tracks.append((
                track_id,
                " ".join(rng.sample(TITLE_WORDS, rng.choice([1, 2, 2, 3]))),
                album_id,
                media,
                genre,
                rng.choice(composers) if rng.random() < 0.7 else None,
                ms,
                ms * rng.randint(28, 34),
                price,
            ))  # fmt: skip
    conn.executemany("INSERT INTO Track VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", tracks)

    employees = [
        (1, "Adams", "Andrew", "General Manager", None, "Edmonton"),
        (2, "Edwards", "Nancy", "Sales Manager", 1, "Calgary"),
        (3, "Peacock", "Jane", "Sales Support Agent", 2, "Calgary"),
        (4, "Park", "Margaret", "Sales Support Agent", 2, "Calgary"),
        (5, "Johnson", "Steve", "Sales Support Agent", 2, "Calgary"),
        (6, "Mitchell", "Michael", "IT Manager", 1, "Calgary"),
        (7, "King", "Robert", "IT Staff", 6, "Lethbridge"),
        (8, "Callahan", "Laura", "IT Staff", 6, "Lethbridge"),
    ]
    conn.executemany(
        "INSERT INTO Employee VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)",
        [
            (eid, last, first, title, boss,
             f"{1958 + eid * 2}-0{1 + eid % 9}-1{eid % 9} 00:00:00",
             f"20{10 + eid % 6}-0{1 + eid % 9}-0{1 + eid % 9} 00:00:00",
             f"{100 + eid * 7} {rng.choice(TITLE_WORDS)} Street", city, "AB", "Canada",
             f"T{eid}K 2N1", f"+1 (403) 555-{1000 + eid:04d}", f"+1 (403) 555-{2000 + eid:04d}",
             f"{first.lower()}@chinookcorp.com")
            for eid, last, first, title, boss, city in employees
        ],
    )  # fmt: skip

    countries = []
    for country, cities in COUNTRY_CITIES:
        countries += [(country, cities)] * COUNTRY_WEIGHTS.get(country, 1)
    customers = []
    for cid, (country, cities) in enumerate(countries, 1):
        first, last = rng.choice(FIRST_NAMES), rng.choice(LAST_NAMES)
        city = cities[(cid - 1) % len(cities)]
        customers.append((
            cid, first, last,
            rng.choice([None, None, None, "Embraer", "JetBrains s.r.o.", "Woodstock Discos",
                        "Banco do Brasil S.A.", "Riotur", "Telus", "Rogers Canada",
                        "Microsoft Corporation", "Apple Inc.", "Google Inc."]),
            f"{rng.randint(1, 999)} {rng.choice(TITLE_WORDS)} Avenue", city,
            rng.choice(["CA", "NY", "WA", "TX", "QC", "ON", "SP", "RJ"])
            if country in ("USA", "Canada", "Brazil") else None,
            country, f"{rng.randint(10000, 99999)}",
            f"+{rng.randint(1, 99)} {rng.randint(100, 999)} {rng.randint(1000000, 9999999)}", None,
            f"{first.lower()}.{last.lower()}@example.com".replace(" ", ""),
            rng.choice([3, 4, 5]),
        ))  # fmt: skip
    conn.executemany(
        "INSERT INTO Customer VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)", customers
    )

    track_prices = {t[0]: t[8] for t in tracks}
    invoices, lines = [], []
    start = date(2021, 1, 1)
    line_id = 0
    for invoice_id in range(1, 413):
        customer = customers[(invoice_id * 7) % len(customers)]
        when = start + timedelta(days=int(invoice_id * 1825 / 412) + rng.randint(0, 3))
        total = 0.0
        for track in rng.sample(range(1, len(tracks) + 1), rng.choice([1, 2, 2, 4, 6, 9, 14])):
            line_id += 1
            price = track_prices[track]
            lines.append((line_id, invoice_id, track, price, 1))
            total += price
        invoices.append((
            invoice_id, customer[0], f"{when.isoformat()} 00:00:00", customer[4], customer[5],
            customer[6], customer[7], customer[8], round(total, 2),
        ))  # fmt: skip
    conn.executemany("INSERT INTO Invoice VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)", invoices)
    conn.executemany("INSERT INTO InvoiceLine VALUES (?, ?, ?, ?, ?)", lines)

    playlist_tracks = set()
    for playlist_id in range(1, len(PLAYLISTS) + 1):
        size = rng.randint(5, 200)
        for track in rng.sample(range(1, len(tracks) + 1), size):
            playlist_tracks.add((playlist_id, track))
    conn.executemany("INSERT INTO PlaylistTrack VALUES (?, ?)", sorted(playlist_tracks))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    parser.add_argument("-o", "--output", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--synthetic", action="store_true", help="skip download, generate data")
    parser.add_argument("--force", action="store_true", help="overwrite an existing file")
    args = parser.parse_args(argv)

    output: Path = args.output
    if output.exists() and not args.force:
        print(f"{output} already exists (use --force to replace it).")
        return 0
    if output.exists():
        output.unlink()

    if not args.synthetic:
        try:
            download_chinook(output)
            print(f"Downloaded Chinook to {output}")
            print(f"Try: sqlsage index sqlite:///{output.as_posix()}")
            return 0
        except (httpx.HTTPError, OSError, ValueError) as exc:
            print(
                f"Download failed ({exc}); generating a synthetic Chinook instead.", file=sys.stderr
            )

    create_synthetic_chinook(output)
    print(f"Created synthetic Chinook database at {output}")
    print(f"Try: sqlsage index sqlite:///{output.as_posix()}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
