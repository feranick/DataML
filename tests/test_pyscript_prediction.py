"""Exercise the single-performance page without a browser or trained models."""

import importlib.util
import pickle
import sys
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import AsyncMock, Mock, patch

import pandas as pd


APP = Path(__file__).resolve().parents[1] / "web/DataML_DF/pyscript-single-performance"


class Regressor:
    def predict(self, rows):
        return rows[:, 0]


class TestPrediction(unittest.IsolatedAsyncioTestCase):
    @classmethod
    def setUpClass(cls):
        spec = importlib.util.spec_from_file_location("prediction", APP / "main.py")
        cls.app = importlib.util.module_from_spec(spec)
        browser = SimpleNamespace(document=None, fetch=None, Blob=None, URL=None)
        with patch.dict(sys.modules, js=browser, pyscript=browser, libDataML=SimpleNamespace()):
            spec.loader.exec_module(cls.app)

    def setUp(self):
        self.model = SimpleNamespace(value="Perf1_model1")
        self.output = SimpleNamespace(innerText="")
        self.download = SimpleNamespace(innerHTML="previous result")
        self.file = Mock(value="samples.csv")
        csv = pd.DataFrame({"sample": [7]}, index=["x"]).to_csv().encode()
        buffer = SimpleNamespace(to_bytes=lambda: csv)
        self.file.files.item.return_value = SimpleNamespace(
            name="samples.csv", arrayBuffer=AsyncMock(return_value=buffer))
        elements = {"model": self.model, "output": self.output, "button": Mock(),
                    "inputFile": self.file, "download-area": self.download, "Entry0": Mock(value="7")}
        self.app.document = SimpleNamespace(querySelector=lambda s: elements[s[1:]],
                                            getElementById=elements.__getitem__)
        self.files = {
            "DataML_DF.ini": (APP / self.model.value / "DataML_DF.ini").read_text(),
            "config.txt": "x",
            "model_DF_GradientBoostingRegressor.pkl": pickle.dumps(Regressor()),
        }

        async def get_file(folder, name, binary):
            return self.files[name.lstrip("/")]

        self.app.getFile = get_file
        self.app.create_csv_download = AsyncMock()

    async def test_bad_model_allows_another_selection(self):
        name = "model_DF_GradientBoostingRegressor.pkl"
        good_model = self.files[name]
        self.files[name] = b""
        await self.app.getModel(None)
        self.assertFalse(self.model.disabled)
        self.assertIn(f"{self.model.value}/{name}", self.output.innerText)
        self.assertTrue(self.file.disabled)

        self.files[name] = good_model
        await self.app.getModel(None)
        self.assertFalse(self.file.disabled)

    async def test_manual_prediction_reports_bad_normalizer(self):
        self.files["DataML_DF.ini"] = self.files["DataML_DF.ini"].replace(
            "normalize = False", "normalize = True")
        self.files["norm_file.pkl"] = b"not a pickle"
        await self.app.singlePredict(None)
        self.assertIn("norm_file.pkl", self.output.innerText)

    async def test_csv_reports_bad_encoder_and_allows_retry(self):
        self.files["DataML_DF.ini"] = self.files["DataML_DF.ini"].replace(
            "regressor = True", "regressor = False")
        self.files["model_DF_GradientBoostingClassifier.pkl"] = pickle.dumps(Regressor())
        self.files["model_le.pkl"] = b""
        await self.app.batchPredict(None)
        self.assertIn("model_le.pkl", self.output.innerText)
        self.assertEqual(self.file.value, "")
        self.assertEqual(self.download.innerHTML, "")
        self.app.create_csv_download.assert_not_awaited()

    async def test_prediction_without_optional_ad_model(self):
        await self.app.singlePredict(None)
        self.assertIn("Perf1 = 7", self.output.innerText)
        await self.app.batchPredict(None)
        self.assertIn("sample = 7", self.output.innerText)
        self.app.create_csv_download.assert_awaited_once()
