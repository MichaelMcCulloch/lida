"""Composition root for the web delivery layer.

Holds the process-wide singletons (the LLM text generator and the LIDA
:class:`~lida.components.manager.Manager`) plus the on-disk paths the upload
pipeline writes to. Both :mod:`lida.web.app` (routes) and
:mod:`lida.web.pipeline` (orchestration) reach these through attribute access
on this module — e.g. ``runtime.lida`` — so tests can patch them in one place.
"""

import logging
import os

import matplotlib

matplotlib.use("Agg")  # headless rendering — must precede any pyplot import

from ..components import Manager
from ..components.litellm_generator import LiteLLMTextGenerator

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger("lida")

textgen = LiteLLMTextGenerator()
logger.info("Initialized LiteLLMTextGenerator base_url=%s model=%s", textgen.base_url, textgen.model_name)

lida = Manager(text_gen=textgen)

api_docs = os.environ.get("LIDA_API_DOCS", "False") == "True"

root_file_path = os.path.dirname(os.path.abspath(__file__))
static_folder_root = os.path.join(root_file_path, "ui")
files_static_root = os.path.join(root_file_path, "files/")
data_folder = os.path.join(root_file_path, "files/data")
os.makedirs(data_folder, exist_ok=True)
os.makedirs(files_static_root, exist_ok=True)
os.makedirs(static_folder_root, exist_ok=True)
