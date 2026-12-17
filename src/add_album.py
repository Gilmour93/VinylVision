import argparse
import sys

from utils.config import load_config
from core.album_pipeline import AlbumDataPipeline


def main():
    parser = argparse.ArgumentParser(
        description="Add an album to the local VinylVision database (text search or Discogs release ID)."
    )
    parser.add_argument("--id", dest="release_id", type=int,
                        help="Numeric Discogs release ID (e.g. 249504 from discogs.com/release/249504)")
    parser.add_argument("query", nargs="*", help="Search query, e.g. \"Pink Floyd Dark Side of the Moon\"")
    args = parser.parse_args()

    album_query = " ".join(args.query).strip()
    if args.release_id is None and not album_query:
        parser.print_usage()
        print("[ERROR] Please specify a search query or --id <DISCOGS_RELEASE_ID>.")
        sys.exit(1)

    target = f"release ID {args.release_id}" if args.release_id is not None else f"'{album_query}'"
    print(f"--> Loading configuration and pipeline for: {target}...")
    config = load_config()

    pipeline = AlbumDataPipeline(
        discogs_key=config.discogs.consumer_key,
        discogs_secret=config.discogs.consumer_secret
    )

    if not pipeline.initialize():
        print("[ERROR] Pipeline initialization failed.")
        sys.exit(1)

    print("--> Searching Discogs, downloading cover, and extracting embedding...")
    if args.release_id is not None:
        results = pipeline.process_release_id(str(args.release_id))
    else:
        results = pipeline.process_album(album_query)

    if results:
        print("\n[SUCCESS] Album stored in local database!")
        for res in results:
            meta = res.get('metadata', {})
            note = " (already present)" if res.get('already_present') else ""
            print(f" - Title: {meta.get('title')}{note}")
            print(f" - Artist: {meta.get('artist')}")
            print(f" - Year: {meta.get('year')}")
        print(f"\nTotal albums in DB: {pipeline.database.get_album_count()}")
    else:
        print("[FAILED] No album found or error during feature extraction.")
        sys.exit(1)


if __name__ == "__main__":
    main()
