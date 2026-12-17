import requests
import time
import json
from pathlib import Path


def download_images(airline, folder, target):
    url = "https://commons.wikimedia.org/w/api.php"

    # search wikimedia for airline aircraft images 
    params = {
        "action": "query",
        "generator": "search",
        "gsrsearch": f'"{airline}" aircraft filetype:bitmap',
        "gsrnamespace": "6",
        "gsrlimit": "50",
        "prop": "imageinfo",
        "iiprop": "url|extmetadata",
        "format": "json"
    }

    headers = {
        "User-Agent": "AirlineClassifier/1.0 (https://github.com/e-galindomunoz/airline-classifier)"
    }

    output_dir = Path(f"data/raw/{folder}")
    output_dir.mkdir(parents=True, exist_ok=True)

    downloaded = len(list(output_dir.iterdir()))

    while downloaded < target:

        response = requests.get(
            url,
            params=params,
            headers=headers,
            timeout=30
        )

        response.raise_for_status()
        data = response.json()

        if "query" not in data:
            if data.get("error", {}).get("code") == "cirrussearch-too-busy-error":
                print("Search server busy. Retrying in 60 seconds.")
                time.sleep(60)
                continue

            print(json.dumps(data, indent=2))
            raise SystemExit

        pages = data["query"]["pages"]

        for page in pages.values():
            title = page["title"]
            image_info = page["imageinfo"][0]
            image_url = image_info["url"]

            filename = title.removeprefix("File:")
            file_path = output_dir / filename

            # skips already downloaded images 
            if file_path.exists():
                continue

            image_response = requests.get(
                image_url,
                headers=headers,
                timeout=30
            )

            if image_response.status_code == 429:
                print("Rate limit reached.")
                print(image_response.headers.get("Retry-After"))
                raise SystemExit

            image_response.raise_for_status()

            file_path.write_bytes(image_response.content)

            print(f"Downloaded: {filename}")

            downloaded += 1
            if downloaded >= target:
                break

            # waits after download for rate-limit
            time.sleep(3)
        
        if "continue" not in data:
            break

        # moves to next set of search results 
        params.update(data["continue"])

download_images("American Airlines", "american", 250)
download_images("Delta Air Lines", "delta", 250)
download_images("United Airlines", "united", 250)
download_images("Southwest Airlines", "southwest", 250)
download_images("JetBlue", "jetblue", 250)