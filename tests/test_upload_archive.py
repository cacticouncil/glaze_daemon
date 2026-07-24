import io
import json
import unittest
import zipfile

from PIL import Image

from backend import UploadValidationError, parse_upload_archive


def jpeg_bytes(color=(40, 90, 180)):
    output = io.BytesIO()
    Image.new("RGB", (8, 8), color).save(output, format="JPEG")
    return output.getvalue()


def zip_bytes(files):
    output = io.BytesIO()
    with zipfile.ZipFile(output, "w", zipfile.ZIP_DEFLATED) as archive:
        for path, contents in files.items():
            archive.writestr(path, contents)
    return output.getvalue()


class UploadArchiveTests(unittest.TestCase):
    def test_parses_valid_tile_export(self):
        annotation = {
            "annotation": {
                "ColorL": 52.0,
                "ColorA": 4.0,
                "ColorB": -18.0,
                "GlazeType": "Glossy",
            },
            "imageUrl": "images/ann_test.jpg",
        }
        archive = zip_bytes(
            {
                "001-board/annotations.json": json.dumps([annotation]),
                "001-board/images/ann_test.jpg": jpeg_bytes(),
            }
        )

        records = parse_upload_archive(archive)

        self.assertEqual(len(records), 1)
        self.assertEqual(records[0]["annotation"]["GlazeType"], "Glossy")
        self.assertEqual(
            records[0]["source_path"],
            "001-board/images/ann_test.jpg",
        )

    def test_rejects_archive_without_annotations(self):
        archive = zip_bytes({"readme.txt": "no annotations"})

        with self.assertRaisesRegex(
            UploadValidationError,
            "No annotations.json",
        ):
            parse_upload_archive(archive)

    def test_rejects_annotation_with_missing_image(self):
        annotation = {
            "annotation": {"GlazeType": "Glossy"},
            "imageUrl": "images/missing.jpg",
        }
        archive = zip_bytes(
            {
                "001-board/annotations.json": json.dumps([annotation]),
            }
        )

        with self.assertRaisesRegex(UploadValidationError, "image is missing"):
            parse_upload_archive(archive)

    def test_rejects_empty_annotation_list(self):
        archive = zip_bytes(
            {
                "001-board/annotations.json": "[]",
            }
        )

        with self.assertRaisesRegex(
            UploadValidationError,
            "no tile annotations",
        ):
            parse_upload_archive(archive)

    def test_rejects_invalid_tile_image(self):
        annotation = {
            "annotation": {"GlazeType": "Glossy"},
            "imageUrl": "images/not-an-image.jpg",
        }
        archive = zip_bytes(
            {
                "001-board/annotations.json": json.dumps([annotation]),
                "001-board/images/not-an-image.jpg": b"not an image",
            }
        )

        with self.assertRaisesRegex(UploadValidationError, "image is invalid"):
            parse_upload_archive(archive)

    def test_rejects_duplicate_tile_image_content(self):
        image = jpeg_bytes()
        archive = zip_bytes(
            {
                "001-board/annotations.json": json.dumps(
                    [
                        {
                            "annotation": {"GlazeType": "Glossy"},
                            "imageUrl": "images/first.jpg",
                        },
                        {
                            "annotation": {"GlazeType": "Matte"},
                            "imageUrl": "images/second.jpg",
                        },
                    ]
                ),
                "001-board/images/first.jpg": image,
                "001-board/images/second.jpg": image,
            }
        )

        with self.assertRaisesRegex(
            UploadValidationError,
            "Duplicate tile image content",
        ):
            parse_upload_archive(archive)


if __name__ == "__main__":
    unittest.main()
