'''
  ******************************************************************************************
      Assembly:                Jeni
      Filename:                app.py
      Author:                  Terry D. Eppler
      Created:                 05-31-2022

      Last Modified By:        Terry D. Eppler
      Last Modified On:        12-27-2025
  ******************************************************************************************
  <copyright file="app.py" company="Terry D. Eppler">

	     app.py
	     Copyright ©  2022  Terry Eppler

     Permission is hereby granted, free of charge, to any person obtaining a copy
     of this software and associated documentation files (the “Software”),
     to deal in the Software without restriction,
     including without limitation the rights to use,
     copy, modify, merge, publish, distribute, sublicense,
     and/or sell copies of the Software,
     and to permit persons to whom the Software is furnished to do so,
     subject to the following conditions:

     The above copyright notice and this permission notice shall be included in all
     copies or substantial portions of the Software.

     THE SOFTWARE IS PROVIDED “AS IS”, WITHOUT WARRANTY OF ANY KIND, EXPRESS OR IMPLIED,
     INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
     FITNESS FOR A PARTICULAR PURPOSE AND NON-INFRINGEMENT.
     IN NO EVENT SHALL THE AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM,
     DAMAGES OR OTHER LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE,
     ARISING FROM, OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER
     DEALINGS IN THE SOFTWARE.

     You can contact me at:  terryeppler@gmail.com or eppler.terry@epa.gov

  </copyright>
  <summary>
    app.py
  </summary>
  ******************************************************************************************
'''
from __future__ import annotations

import base64
import hashlib
from pathlib import Path
import os
import sqlite3
import tempfile
import math
import time
import re
import io
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import tiktoken
from reportlab.lib.pagesizes import LETTER
import config as cfg
import sqlite_vec
import streamlit as st
from typing import List, Dict, Any, Optional, Tuple
from boogr import Error, Logger
from reportlab.lib.pagesizes import LETTER
from reportlab.pdfgen import canvas
from sentence_transformers import SentenceTransformer
from typing import TYPE_CHECKING

if TYPE_CHECKING:
	from google.cloud.storage.blob import Blob

try:
	import fitz
except Exception:
	fitz = None
from gemini import (Chat, Images, Embeddings, Transcription, Translation, TTS, Files, FileSearch,
	CloudBuckets)

# ======================================================================================
# SESSION STATE INITIALIZATION
# ======================================================================================

if 'gemini_api_key' not in st.session_state:
	st.session_state[ 'gemini_api_key' ] = ''

if 'google_api_key' not in st.session_state:
	st.session_state[ 'google_api_key' ] = ''

if 'google_cse_id' not in st.session_state:
	st.session_state[ 'google_cse_id' ] = ''

if 'google_cloud_project_id' not in st.session_state:
	st.session_state[ 'google_cloud_project_id' ] = ''

if 'google_cloud_location' not in st.session_state:
	st.session_state[ 'google_cloud_location' ] = ''

if 'googlemaps_api_key' not in st.session_state:
	st.session_state[ 'googlemaps_api_key' ] = ''

if 'geocoding_api_key' not in st.session_state:
	st.session_state[ 'geocoding_api_key' ] = ''

if st.session_state.gemini_api_key == '':
	default = cfg.GEMINI_API_KEY
	if default:
		st.session_state.gemini_api_key = default

if st.session_state.google_api_key == '':
	default = cfg.GOOGLE_API_KEY
	if default:
		st.session_state.google_api_key = default

if st.session_state.google_cse_id == '':
	default = cfg.GOOGLE_CSE_ID
	if default:
		st.session_state.google_cse_id = default
		os.environ[ 'GOOGLE_CSE_ID' ] = default

if st.session_state.googlemaps_api_key == '':
	default = cfg.GOOGLEMAPS_API_KEY
	if default:
		st.session_state.googlemaps_api_key = default
		os.environ[ 'GOOGLEMAPS_API_KEY' ] = default

if st.session_state.google_cloud_location == '':
	default = cfg.GOOGLE_CLOUD_LOCATION
	if default:
		st.session_state.google_cloud_location = default
		os.environ[ 'GOOGLE_CLOUD_LOCATION' ] = default

if st.session_state.google_cloud_project_id == '':
	default = cfg.GOOGLE_CLOUD_PROJECT_ID
	if default:
		st.session_state.google_cloud_project_id = default

if 'mode' not in st.session_state or st.session_state[ 'mode' ] is None:
	st.session_state[ 'mode' ] = 'Text'

if 'messages' not in st.session_state:
	st.session_state.messages: List[ Dict[ str, Any ] ] = [ ]

if 'last_call_usage' not in st.session_state:
	st.session_state.last_call_usage = { 'prompt_tokens': 0, 'completion_tokens': 0,
		'total_tokens': 0 }

if 'token_usage' not in st.session_state:
	st.session_state.token_usage = { 'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0 }

if 'files' not in st.session_state:
	st.session_state.files: List[ str ] = [ ]

if 'use_semantic' not in st.session_state:
	st.session_state[ 'use_semantic' ] = False

if 'is_grounded' not in st.session_state:
	st.session_state[ 'is_grounded' ] = False

if 'selected_prompt_id' not in st.session_state:
	st.session_state[ 'selected_prompt_id' ] = ''

if 'pending_system_prompt_name' not in st.session_state:
	st.session_state[ 'pending_system_prompt_name' ] = ''

# ----------MODEL PARAMETERS --------------------------------

if 'text_model' not in st.session_state:
	st.session_state[ 'text_model' ] = ''

if 'image_model' not in st.session_state:
	st.session_state[ 'image_model' ] = ''

if 'audio_model' not in st.session_state:
	st.session_state[ 'audio_model' ] = ''

if 'tts_model' not in st.session_state:
	st.session_state[ 'tts_model' ] = ''

if 'transcription_model' not in st.session_state:
	st.session_state[ 'transcription_model' ] = ''

if 'translation_model' not in st.session_state:
	st.session_state[ 'translation_model' ] = ''

if 'docqna_model' not in st.session_state:
	st.session_state[ 'docqna_model' ] = ''

if 'embedding_model' not in st.session_state:
	st.session_state[ 'embedding_model' ] = ''

if 'files_model' not in st.session_state:
	st.session_state[ 'files_model' ] = ''

if 'stores_model' not in st.session_state:
	st.session_state[ 'stores_model' ] = ''

if 'bucket_model' not in st.session_state:
	st.session_state[ 'bucket_model' ] = ''

# -------- INSTRUCTION VARIABLES ----------------------

if 'instructions' not in st.session_state:
	st.session_state[ 'instructions' ] = ''

if 'chat_system_instructions' not in st.session_state:
	st.session_state[ 'chat_system_instructions' ] = ''

if 'text_system_instructions' not in st.session_state:
	st.session_state[ 'text_system_instructions' ] = ''

if 'image_system_instructions' not in st.session_state:
	st.session_state[ 'image_system_instructions' ] = ''

if 'audio_system_instructions' not in st.session_state:
	st.session_state[ 'audio_system_instructions' ] = ''

if 'docqna_system_instructions' not in st.session_state:
	st.session_state[ 'docqna_system_instructions' ] = ''

if 'files_system_instructions' not in st.session_state:
	st.session_state[ 'files_system_instructions' ] = ''

if 'stores_system_instructions' not in st.session_state:
	st.session_state[ 'stores_system_instructions' ] = ''

if 'bucket_system_instructions' not in st.session_state:
	st.session_state[ 'bucket_system_instructions' ] = ''

# ----------MODEL PARAMETERS --------------------------------

if 'text_model' not in st.session_state:
	st.session_state[ 'text_model' ] = ''

if 'image_model' not in st.session_state:
	st.session_state[ 'image_model' ] = ''

if 'audio_model' not in st.session_state:
	st.session_state[ 'audio_model' ] = ''

if 'embedding_model' not in st.session_state:
	st.session_state[ 'embedding_model' ] = ''

if 'docqna_model' not in st.session_state:
	st.session_state[ 'docqna_model' ] = ''

if 'files_model' not in st.session_state:
	st.session_state[ 'files_model' ] = ''

if 'stores_model' not in st.session_state:
	st.session_state[ 'stores_model' ] = ''

if 'bucket_model' not in st.session_state:
	st.session_state[ 'bucket_model' ] = ''

if 'tts_model' not in st.session_state:
	st.session_state[ 'tts_model' ] = ''

if 'transcription_model' not in st.session_state:
	st.session_state[ 'transcription_model' ] = ''

if 'translation_model' not in st.session_state:
	st.session_state[ 'translation_model' ] = ''

# --------TEXT-GENERATION PARAMETERS--------------------

if 'text_file_search_store_names' not in st.session_state:
	st.session_state[ 'text_file_search_store_names' ] = [ ]

if 'selected_filestore_id' not in st.session_state:
	st.session_state[ 'selected_filestore_id' ] = ''

if 'selected_filestore_label' not in st.session_state:
	st.session_state[ 'selected_filestore_label' ] = ''

if 'text_number' not in st.session_state:
	st.session_state[ 'text_number' ] = 0

if 'text_top_k' not in st.session_state:
	st.session_state[ 'text_top_k' ] = 0

if 'text_max_urls' not in st.session_state:
	st.session_state[ 'text_max_urls' ] = 0

if 'text_google_grounding' not in st.session_state:
	st.session_state[ 'text_google_grounding' ] = False

if 'text_max_tokens' not in st.session_state:
	st.session_state[ 'text_max_tokens' ] = 0

if 'text_temperature' not in st.session_state:
	st.session_state[ 'text_temperature' ] = 0.0

if 'text_top_percent' not in st.session_state:
	st.session_state[ 'text_top_percent' ] = 0.0

if 'text_frequency_penalty' not in st.session_state:
	st.session_state[ 'text_frequency_penalty' ] = 0.0

if 'text_presence_penalty' not in st.session_state:
	st.session_state[ 'text_presence_penalty' ] = 0.0

if 'text_stream' not in st.session_state:
	st.session_state[ 'text_stream' ] = False

if 'text_background' not in st.session_state:
	st.session_state[ 'text_background' ] = False

if 'text_response_format' not in st.session_state:
	st.session_state[ 'text_response_format' ] = ''

if 'text_tool_choice' not in st.session_state:
	st.session_state[ 'text_tool_choice' ] = ''

if 'text_resolution' not in st.session_state:
	st.session_state[ 'text_resolution' ] = ''

if 'text_content' not in st.session_state:
	st.session_state[ 'text_content' ] = ' '

if 'text_media_resolution' not in st.session_state:
	st.session_state[ 'text_media_resolution' ] = ''

if 'text_reasoning' not in st.session_state:
	st.session_state[ 'text_reasoning' ] = ''

if 'text_response_schema' not in st.session_state:
	st.session_state[ 'text_response_schema' ] = ''

if 'text_safety_profile' not in st.session_state:
	st.session_state[ 'text_safety_profile' ] = ''

if 'text_messages' not in st.session_state:
	st.session_state[ 'text_messages' ] = [ ]

if 'text_stops' not in st.session_state:
	st.session_state[ 'text_stops' ] = [ ]

if 'text_modalities' not in st.session_state:
	st.session_state[ 'text_modalities' ] = [ ]

if 'text_urls' not in st.session_state:
	st.session_state[ 'text_urls' ] = [ ]

if 'text_tools' not in st.session_state:
	st.session_state[ 'text_tools' ] = [ ]

if 'text_context' not in st.session_state:
	st.session_state[ 'text_context' ] = [ ]

if 'text_gemini_history' not in st.session_state:
	st.session_state[ 'text_gemini_history' ] = [ ]

# --------IMAGE-GENERATION PARAMETERS--------------------

if 'image_max_tokens' not in st.session_state:
	st.session_state[ 'image_max_tokens' ] = 0

if 'image_temperature' not in st.session_state:
	st.session_state[ 'image_temperature' ] = 0.0

if 'image_top_percent' not in st.session_state:
	st.session_state[ 'image_top_percent' ] = 0.0

if 'image_number' not in st.session_state:
	st.session_state[ 'image_number' ] = 1

if 'image_aspect_ratio' not in st.session_state:
	st.session_state[ 'image_aspect_ratio' ] = ''

if 'image_mime_type' not in st.session_state:
	st.session_state[ 'image_mime_type' ] = ''

if 'image_input' not in st.session_state:
	st.session_state[ 'image_input' ] = [ ]

if 'image_tools' not in st.session_state:
	st.session_state[ 'image_tools' ] = [ ]

if 'image_modality' not in st.session_state:
	st.session_state[ 'image_modality' ] = ''

if 'image_grounded' not in st.session_state:
	st.session_state[ 'image_grounded' ] = False

if 'image_image_search' not in st.session_state:
	st.session_state[ 'image_image_search' ] = False

# ------- IMAGE-SPECIFIC PARAMETER---------------

if 'image_mode' not in st.session_state:
	st.session_state[ 'image_mode' ] = ''

if 'image_size' not in st.session_state:
	st.session_state[ 'image_size' ] = ''

# --------AUDIO-GENERATION PARAMETERS--------------------

if 'audio_max_tokens' not in st.session_state:
	st.session_state[ 'audio_max_tokens' ] = 0

if 'audio_temperature' not in st.session_state:
	st.session_state[ 'audio_temperature' ] = 0.0

if 'audio_top_percent' not in st.session_state:
	st.session_state[ 'audio_top_percent' ] = 0.0

if 'audio_frequency_penalty' not in st.session_state:
	st.session_state[ 'audio_frequency_penalty' ] = 0.0

if 'audio_presence_penalty' not in st.session_state:
	st.session_state[ 'audio_presence_penalty' ] = 0.0

if 'audio_background' not in st.session_state:
	st.session_state[ 'audio_background' ] = False

if 'audio_store' not in st.session_state:
	st.session_state[ 'audio_store' ] = False

if 'audio_stream' not in st.session_state:
	st.session_state[ 'audio_stream' ] = False

if 'audio_tool_choice' not in st.session_state:
	st.session_state[ 'audio_tool_choice' ] = ''

if 'audio_reasoning' not in st.session_state:
	st.session_state[ 'audio_reasoning' ] = ''

if 'audio_response_format' not in st.session_state:
	st.session_state[ 'audio_response_format' ] = ''

if 'audio_format' not in st.session_state:
	st.session_state[ 'audio_format' ] = ''

if 'audio_input' not in st.session_state:
	st.session_state[ 'audio_input' ] = ''

if 'audio_media_resolution' not in st.session_state:
	st.session_state[ 'audio_media_resolution' ] = ''

if 'audio_stops' not in st.session_state:
	st.session_state[ 'audio_stops' ] = [ ]

if 'audio_includes' not in st.session_state:
	st.session_state[ 'audio_includes' ] = [ ]

if 'audio_tools' not in st.session_state:
	st.session_state.audio_tools: List[ Dict[ str, Any ] ] = [ ]

if 'audio_context' not in st.session_state:
	st.session_state.audio_context: List[ Dict[ str, Any ] ] = [ ]

if 'audio_messages' not in st.session_state:
	st.session_state[ 'audio_messages' ] = [ ]

if 'audio_output_bytes' not in st.session_state:
	st.session_state[ 'audio_output_bytes' ] = None

# -------AUDIO-SPECIFIC PARAMETERS--------------

if 'audio_task' not in st.session_state:
	st.session_state[ 'audio_task' ] = ''

if 'audio_file' not in st.session_state:
	st.session_state[ 'audio_file' ] = ''

if 'audio_rate' not in st.session_state:
	st.session_state[ 'audio_rate' ] = ''

if 'audio_language' not in st.session_state:
	st.session_state[ 'audio_language' ] = ''

if 'audio_voice' not in st.session_state:
	st.session_state[ 'audio_voice' ] = ''

if 'audio_start_time' not in st.session_state:
	st.session_state[ 'audio_start_time' ] = 0.0

if 'audio_end_time' not in st.session_state:
	st.session_state[ 'audio_end_time' ] = 0.0

if 'audio_loop' not in st.session_state:
	st.session_state[ 'audio_loop' ] = False

if 'audio_autoplay' not in st.session_state:
	st.session_state[ 'audio_autoplay' ] = False

if 'audio_output' not in st.session_state:
	st.session_state[ 'audio_output' ] = ''

# ------ DOCQNA GENERATION PARAMETERS ------------

if 'docqna_max_tools' not in st.session_state:
	st.session_state[ 'docqna_max_tools' ] = 0

if 'docqna_max_tokens' not in st.session_state:
	st.session_state[ 'docqna_max_tokens' ] = 0

if 'docqna_max_calls' not in st.session_state:
	st.session_state[ 'docqna_max_calls' ] = 0

if 'docqna_temperature' not in st.session_state:
	st.session_state[ 'docqna_temperature' ] = 0.0

if 'docqna_top_percent' not in st.session_state:
	st.session_state[ 'docqna_top_percent' ] = 0.0

if 'docqna_frequency_penalty' not in st.session_state:
	st.session_state[ 'docqna_frequency_penalty' ] = 0.0

if 'docqna_presence_penalty' not in st.session_state:
	st.session_state[ 'docqna_presence_penalty' ] = 0.0

if 'docqna_number' not in st.session_state:
	st.session_state[ 'docqna_number' ] = 0

if 'docqna_top_k' not in st.session_state:
	st.session_state[ 'docqna_top_k' ] = 0

if 'docqna_max_searches' not in st.session_state:
	st.session_state[ 'docqna_max_searches' ] = 0

if 'docqna_parallel_tools' not in st.session_state:
	st.session_state[ 'docqna_parallel_tools' ] = False

if 'docqna_background' not in st.session_state:
	st.session_state[ 'docqna_background' ] = False

if 'docqna_store' not in st.session_state:
	st.session_state[ 'docqna_store' ] = False

if 'docqna_stream' not in st.session_state:
	st.session_state[ 'docqna_stream' ] = False

if 'docqna_response_format' not in st.session_state:
	st.session_state[ 'docqna_response_format' ] = ''

if 'docqna_tool_choice' not in st.session_state:
	st.session_state[ 'docqna_tool_choice' ] = ''

if 'docqna_resolution' not in st.session_state:
	st.session_state[ 'docqna_resolution' ] = ''

if 'docqna_media_resolution' not in st.session_state:
	st.session_state[ 'docqna_media_resolution' ] = ''

if 'docqna_reasoning' not in st.session_state:
	st.session_state[ 'docqna_reasoning' ] = ''

if 'docqna_input' not in st.session_state:
	st.session_state[ 'docqna_input' ] = ''

if 'docqna_stops' not in st.session_state:
	st.session_state[ 'docqna_stops' ] = ''

if 'docqna_modalities' not in st.session_state:
	st.session_state[ 'docqna_modalities' ] = [ ]

if 'docqna_include' not in st.session_state:
	st.session_state[ 'docqna_include' ] = [ ]

if 'docqna_domains' not in st.session_state:
	st.session_state[ 'docqna_domains' ] = [ ]

if 'docqna_tools' not in st.session_state:
	st.session_state[ 'docqna_tools' ] = [ ]

if 'docqna_context' not in st.session_state:
	st.session_state[ 'docqna_context' ] = [ ]

if 'docqna_content' not in st.session_state:
	st.session_state[ 'docqna_content' ] = [ ]

# ------- DOCQA-SPECIFIC PARAMATERS  ---------------------------

if 'docqna_files' not in st.session_state:
	st.session_state[ 'docqna_files' ] = [ ]

if 'docqna_uploaded' not in st.session_state:
	st.session_state[ 'docqna_uploaded' ] = ''

if 'docqna_messages' not in st.session_state:
	st.session_state.docqna_messages = [ ]

if 'docqna_gemini_history' not in st.session_state:
	st.session_state[ 'docqna_gemini_history' ] = [ ]

if 'docqna_active_docs' not in st.session_state:
	st.session_state.docqna_active_docs = [ ]

if 'docqna_source' not in st.session_state:
	st.session_state.docqna_source = ''

if 'docqna_multi_mode' not in st.session_state:
	st.session_state.docqna_multi_mode = False

if 'uploaded' not in st.session_state:
	st.session_state[ 'uploaded' ] = [ ]


if 'doc_bytes' not in st.session_state:
	st.session_state[ 'doc_bytes' ] = { }

if 'doc_source' not in st.session_state:
	st.session_state[ 'doc_source' ] = 'uploadlocal'

if 'docqna_vec_ready' not in st.session_state:
	st.session_state[ 'docqna_vec_ready' ] = False

if 'docqna_fingerprint' not in st.session_state:
	st.session_state[ 'docqna_fingerprint' ] = ''

if 'docqna_chunk_count' not in st.session_state:
	st.session_state[ 'docqna_chunk_count' ] = 0

if 'docqna_fallback_rows' not in st.session_state:
	st.session_state[ 'docqna_fallback_rows' ] = [ ]

if 'files_purpose' not in st.session_state:
	st.session_state[ 'files_purpose' ] = ''

if 'files_type' not in st.session_state:
	st.session_state[ 'files_type' ] = ''

if 'files_id' not in st.session_state:
	st.session_state[ 'files_id' ] = ''

if 'files_url' not in st.session_state:
	st.session_state[ 'files_url' ] = ''

if 'files_table' not in st.session_state:
	st.session_state[ 'files_table' ] = ''

if 'files_messages' not in st.session_state:
	st.session_state.files_messages: List[ Dict[ str, Any ] ] = [ ]

# ------- EMBEDDING-SPECIFIC PARAMETERS ----------------------

if 'embedding_model' not in st.session_state:
	st.session_state[ 'embedding_model' ] = ''

if 'embeddings_dimensions' not in st.session_state:
	st.session_state[ 'embeddings_dimensions' ] = 0

if 'embeddings_chunk_size' not in st.session_state:
	st.session_state[ 'embeddings_chunk_size' ] = 0

if 'embeddings_overlap_amount' not in st.session_state:
	st.session_state[ 'embeddings_overlap_amount' ] = 0

if 'embeddings_input_text' not in st.session_state:
	st.session_state[ 'embeddings_input_text' ] = ''

if 'embeddings_encoding_format' not in st.session_state:
	st.session_state[ 'embeddings_encoding_format' ] = ''

if 'embeddings_method' not in st.session_state:
	st.session_state[ 'embeddings_method' ] = ''

# --------FILES-GENERATION PARAMETERS--------------------

if 'files_max_tokens' not in st.session_state:
	st.session_state[ 'files_max_tokens' ] = 0

if 'files_temperature' not in st.session_state:
	st.session_state[ 'files_temperature' ] = 0.0

if 'files_top_percent' not in st.session_state:
	st.session_state[ 'files_top_percent' ] = 0.0

if 'files_frequency_penalty' not in st.session_state:
	st.session_state[ 'files_frequency_penalty' ] = 0.0

if 'files_presence_penalty' not in st.session_state:
	st.session_state[ 'files_presence_penalty' ] = 0.0

if 'files_background' not in st.session_state:
	st.session_state[ 'files_background' ] = False

if 'files_store' not in st.session_state:
	st.session_state[ 'files_store' ] = False

if 'files_stream' not in st.session_state:
	st.session_state[ 'files_stream' ] = False

if 'files_tool_choice' not in st.session_state:
	st.session_state[ 'files_tool_choice' ] = ''

if 'files_reasoning' not in st.session_state:
	st.session_state[ 'files_reasoning' ] = ''

if 'files_response_format' not in st.session_state:
	st.session_state[ 'files_response_format' ] = ''

if 'files_input' not in st.session_state:
	st.session_state[ 'files_input' ] = ''

if 'files_media_resolution' not in st.session_state:
	st.session_state[ 'files_media_resolution' ] = ''

if 'files_stops' not in st.session_state:
	st.session_state[ 'files_stops' ] = [ ]

if 'files_includes' not in st.session_state:
	st.session_state[ 'files_includes' ] = [ ]

if 'files_tools' not in st.session_state:
	st.session_state.files_tools: List[ Dict[ str, Any ] ] = [ ]

if 'files_context' not in st.session_state:
	st.session_state.files_context: List[ Dict[ str, Any ] ] = [ ]

# ------- FILES-SPECIFIC PARAMETERS --------------------------

if 'files_purpose' not in st.session_state:
	st.session_state[ 'files_purpose' ] = ''

if 'files_type' not in st.session_state:
	st.session_state[ 'files_type' ] = ''

if 'files_id' not in st.session_state:
	st.session_state[ 'files_id' ] = ''

if 'files_url' not in st.session_state:
	st.session_state[ 'files_url' ] = ''

if 'files_table' not in st.session_state:
	st.session_state[ 'files_table' ] = ''

# -------- VECTORSTORES-GENERATION PARAMETERS --------------------

if 'stores_temperature' not in st.session_state:
	st.session_state[ 'stores_temperature' ] = 0.0

if 'stores_top_percent' not in st.session_state:
	st.session_state[ 'stores_top_percent' ] = 0.0

if 'stores_max_tokens' not in st.session_state:
	st.session_state[ 'stores_max_tokens' ] = 0

if 'stores_frequency_penalty' not in st.session_state:
	st.session_state[ 'stores_frequency_penalty' ] = 0.0

if 'stores_presence_penalty' not in st.session_state:
	st.session_state[ 'stores_presence_penalty' ] = 0.0

if 'stores_max_calls' not in st.session_state:
	st.session_state[ 'stores_max_calls' ] = 0

if 'stores_tool_choice' not in st.session_state:
	st.session_state[ 'stores_tool_choice' ] = ''

if 'stores_response_format' not in st.session_state:
	st.session_state[ 'stores_response_format' ] = ''

if 'stores_reasoning' not in st.session_state:
	st.session_state[ 'stores_reasoning' ] = ''

if 'stores_resolution' not in st.session_state:
	st.session_state[ 'stores_resolution' ] = ''

if 'stores_media_resolution' not in st.session_state:
	st.session_state[ 'stores_media_resolution' ] = ''

if 'stores_parallel_tools' not in st.session_state:
	st.session_state[ 'stores_parallel_tools' ] = False

if 'stores_background' not in st.session_state:
	st.session_state[ 'stores_background' ] = False

if 'stores_store' not in st.session_state:
	st.session_state[ 'stores_store' ] = False

if 'stores_stream' not in st.session_state:
	st.session_state[ 'stores_stream' ] = False

if 'stores_input' not in st.session_state:
	st.session_state[ 'stores_input' ] = [ ]

if 'stores_tools' not in st.session_state:
	st.session_state[ 'stores_tools' ] = [ ]

if 'stores_messages' not in st.session_state:
	st.session_state[ 'stores_messages' ] = [ ]

if 'stores_stops' not in st.session_state:
	st.session_state[ 'stores_stops' ] = [ ]

if 'stores_include' not in st.session_state:
	st.session_state[ 'stores_include' ] = [ ]

# ------- VECTORSTORES-SPECIFIC PARAMETERS --------

if 'stores_id' not in st.session_state:
	st.session_state[ 'stores_id' ] = ''

# -------- CLOUDBUCKET-GENERATION PARAMETERS --------------------

if 'bucket_temperature' not in st.session_state:
	st.session_state[ 'bucket_temperature' ] = 0.0

if 'bucket_top_percent' not in st.session_state:
	st.session_state[ 'bucket_top_percent' ] = 0.0

if 'bucket_max_tokens' not in st.session_state:
	st.session_state[ 'bucket_max_tokens' ] = 0

if 'bucket_frequency_penalty' not in st.session_state:
	st.session_state[ 'bucket_frequency_penalty' ] = 0.0

if 'bucket_presence_penalty' not in st.session_state:
	st.session_state[ 'bucket_presence_penalty' ] = 0.0

if 'bucket_max_calls' not in st.session_state:
	st.session_state[ 'bucket_max_calls' ] = 0

if 'bucket_tool_choice' not in st.session_state:
	st.session_state[ 'bucket_tool_choice' ] = ''

if 'bucket_response_format' not in st.session_state:
	st.session_state[ 'bucket_response_format' ] = ''

if 'bucket_reasoning' not in st.session_state:
	st.session_state[ 'bucket_reasoning' ] = ''

if 'bucket_resolution' not in st.session_state:
	st.session_state[ 'bucket_resolution' ] = ''

if 'bucket_media_resolution' not in st.session_state:
	st.session_state[ 'bucket_media_resolution' ] = ''

if 'bucket_parallel_tools' not in st.session_state:
	st.session_state[ 'bucket_parallel_tools' ] = False

if 'bucket_background' not in st.session_state:
	st.session_state[ 'bucket_background' ] = False

if 'bucket_store' not in st.session_state:
	st.session_state[ 'bucket_store' ] = False

if 'bucket_stream' not in st.session_state:
	st.session_state[ 'bucket_stream' ] = False

if 'bucket_input' not in st.session_state:
	st.session_state[ 'bucket_input' ] = [ ]

if 'bucket_tools' not in st.session_state:
	st.session_state[ 'bucket_tools' ] = [ ]

if 'bucket_messages' not in st.session_state:
	st.session_state[ 'bucket_messages' ] = [ ]

if 'bucket_stops' not in st.session_state:
	st.session_state[ 'bucket_stops' ] = [ ]

if 'bucket_include' not in st.session_state:
	st.session_state[ 'bucket_include' ] = [ ]

# ------- CLOUDBUCKET-SPECIFIC PARAMETERS --------

if 'bucket_id' not in st.session_state:
	st.session_state[ 'bucket_id' ] = ''
	
	
# ------ System Instruction Category Policies ------

TEXT_PROMPT_CATEGORIES: Tuple[ str, ... ] = ('Research / Academic', 'Prompt Engineering',
	'Writing / Administrative', 'Compliance / Legal / Budget', 'Business / Finance / Marketing',
	'Software Engineering', 'Data Analytics & Governance', 'Instruction/ Training / Planning',
	'Image Analysis',)

IMAGE_PROMPT_CATEGORIES: Tuple[ str, ... ] = ('Image Generation', 'Image Analysis',
	'Image Editing',)

AUDIO_PROMPT_CATEGORIES: Tuple[ str, ... ] = ('Translation API', 'Transcription API', 'Speech API',)

DOCQNA_PROMPT_CATEGORIES: Tuple[ str, ... ] = ('Research / Academic', 'Prompt Engineering',
	'Writing / Administrative', 'Compliance / Legal / Budget', 'Business / Finance / Marketing',
	'Software Engineering', 'Data Analytics & Governance', 'Instruction/ Training / Planning',
	'Image Analysis',)

FILES_PROMPT_CATEGORIES: Tuple[ str, ... ] = ('Research / Academic', 'Prompt Engineering',
	'Writing / Administrative', 'Compliance / Legal / Budget', 'Business / Finance / Marketing',
	'Software Engineering', 'Data Analytics & Governance', 'Instruction/ Training / Planning',
	'Image Analysis', 'Image Editing',)

FILESEARCHSTORE_PROMPT_CATEGORIES: Tuple[ str, ... ] = ('Research / Academic', 'Prompt Engineering',
	'Writing / Administrative', 'Compliance / Legal / Budget', 'Business / Finance / Marketing',
	'Software Engineering', 'Data Analytics & Governance', 'Instruction/ Training / Planning',
	'Image Analysis', 'Image Editing',)

CLOUDBUCKET_PROMPT_CATEGORIES: Tuple[ str, ... ] = ('Research / Academic', 'Prompt Engineering',
	'Writing / Administrative', 'Compliance / Legal / Budget', 'Business / Finance / Marketing',
	'Software Engineering', 'Data Analytics & Governance', 'Instruction/ Training / Planning',
	'Image Analysis', 'Image Editing',)

# ======================================================================================
# Utilities
# ======================================================================================

def throw_if( name: str, value: object ):
	"""Throw if.
    
    Purpose:
        Supports the Jeni Streamlit application by executing the throw if workflow. The function
        coordinates local state, input validation, and downstream helper calls needed by the
        surrounding application mode.
    
    Args:
        name (str): Name value used by this workflow.
        value (object): Value value used by this workflow.
    
    Raises:
        ValueError: Raised when validation fails or a required value is missing.
    """
	if value is None:
		raise ValueError( f'Argument "{name}" cannot be empty!' )

def extract_usage( resp: Any ) -> Dict[ str, int ]:
	"""Extract token usage from a provider response.

	Purpose:
		Reads usage data from Gemini Interactions responses, Gemini Generate Content responses,
		dictionary responses, and compatible provider response objects. The function normalizes
		each supported provider schema into the token-counter structure consumed by Jeni.

	Args:
		resp (Any): Provider response containing optional usage information.

	Returns:
		Dict[str, int]: Prompt, completion, and total token counts.

	Raises:
		Error: Raised when defined usage information cannot be normalized.
	"""
	try:
		usage: Dict[ str, int ] = { 'prompt_tokens': 0, 'completion_tokens': 0, 'total_tokens': 0, }
		if resp is None:
			return usage
		
		if isinstance( resp, dict ):
			raw = (resp.get( 'usage' ) or resp.get( 'usage_metadata' ) or resp.get(
				'usageMetadata' ))
		else:
			raw = getattr( resp, 'usage', None )
			if raw is None:
				raw = getattr( resp, 'usage_metadata', None )
			
			if raw is None:
				raw = getattr( resp, 'usageMetadata', None )
		
		if raw is None:
			return usage
		
		if isinstance( raw, dict ):
			usage_data: Dict[ str, Any ] = raw
		
		elif hasattr( raw, 'model_dump' ):
			usage_data = raw.model_dump( exclude_none=True )
		
		elif hasattr( raw, 'to_dict' ):
			usage_data = raw.to_dict( )
		
		else:
			usage_data = { 'total_input_tokens': getattr( raw, 'total_input_tokens', None, ),
				'total_output_tokens': getattr( raw, 'total_output_tokens', None, ),
				'total_tokens': getattr( raw, 'total_tokens', None, ),
				'prompt_token_count': getattr( raw, 'prompt_token_count', None, ),
				'candidates_token_count': getattr( raw, 'candidates_token_count', None, ),
				'total_token_count': getattr( raw, 'total_token_count', None, ),
				'prompt_tokens': getattr( raw, 'prompt_tokens', None, ),
				'completion_tokens': getattr( raw, 'completion_tokens', None, ),
				'input_tokens': getattr( raw, 'input_tokens', None, ),
				'output_tokens': getattr( raw, 'output_tokens', None, ), }
		
		prompt_tokens = usage_data.get( 'total_input_tokens' )
		if prompt_tokens is None:
			prompt_tokens = usage_data.get( 'prompt_token_count' )
		
		if prompt_tokens is None:
			prompt_tokens = usage_data.get( 'prompt_tokens' )
		
		if prompt_tokens is None:
			prompt_tokens = usage_data.get( 'input_tokens' )
		
		completion_tokens = usage_data.get( 'total_output_tokens' )
		if completion_tokens is None:
			completion_tokens = usage_data.get( 'candidates_token_count' )
		
		if completion_tokens is None:
			completion_tokens = usage_data.get( 'completion_tokens' )
		
		if completion_tokens is None:
			completion_tokens = usage_data.get( 'output_tokens' )
		
		total_tokens = usage_data.get( 'total_tokens' )
		if total_tokens is None:
			total_tokens = usage_data.get( 'total_token_count' )
		
		usage[ 'prompt_tokens' ] = int( prompt_tokens or 0 )
		usage[ 'completion_tokens' ] = int( completion_tokens or 0 )
		if total_tokens is None:
			usage[ 'total_tokens' ] = (usage[ 'prompt_tokens' ] + usage[ 'completion_tokens' ])
		else:
			usage[ 'total_tokens' ] = int( total_tokens or 0 )
		
		return usage
	except Exception as e:
		exception = Error( e )
		exception.module = 'app'
		exception.cause = 'extract_usage'
		exception.method = 'extract_usage( resp: Any ) -> Dict[ str, int ]'
		Logger( ).write( exception )
		raise exception

def update_counters( resp: Any ) -> None:
	"""Update the Jeni token counters.

	Purpose:
		Extracts normalized usage from the latest provider response, records the current-call
		counts, and adds those values to the cumulative Streamlit session counters.

	Args:
		resp (Any): Provider response containing optional usage information.

	Returns:
		None: This function updates Streamlit session state through side effects.

	Raises:
		Error: Raised when usage extraction or counter mutation fails.
	"""
	try:
		usage = extract_usage( resp )
		st.session_state.last_call_usage = usage
		st.session_state.token_usage[ 'prompt_tokens' ] += usage[ 'prompt_tokens' ]
		st.session_state.token_usage[ 'completion_tokens' ] += usage[ 'completion_tokens' ]
		st.session_state.token_usage[ 'total_tokens' ] += usage[ 'total_tokens' ]
	except Exception as e:
		exception = Error( e )
		exception.module = 'app'
		exception.cause = 'update_counters'
		exception.method = 'update_counters( resp: Any ) -> None'
		Logger( ).write( exception )
		raise exception

def display_value( val: Any ) -> str:
	"""Display value.
    
    Purpose:
        Renders or applies display value behavior in the Streamlit user interface. The function
        centralizes presentation logic so visual output remains consistent across the
        application.
    
    Args:
        val (Any): Val value used by this workflow.
    
    Returns:
        Result produced by the operation.
    """
	if val is None:
		return "—"
	try:
		return str( val )
	except Exception as _logged_exception:
		try:
			error = Error( _logged_exception )
			error.module = 'app'
			error.cause = 'display_value'
			error.method = 'display_value( val: Any )'
			Logger( ).write( error )
		except Exception:
			pass
		return "—"

def display_grounding_sources( sources: List[ Dict[ str, Any ] ] ) -> None:
	"""Present attribution alongside the associated answer.

	Purpose:
		Display provider suggestions separately from source excerpts on initial and repeat renders.

	Args:
		sources (List[Dict[str, Any]]): Grounding records for one completed interaction.

	Returns:
		None: Renders attribution in the existing response area.
	"""
	try:
		throw_if( 'sources', sources )
		citations = [ ]
		for source in sources:
			if source[ 'type' ] == 'google_search_result' and source[ 'metadata' ].get( 'search_suggestions' ):
				st.html( source[ 'metadata' ][ 'search_suggestions' ] )
			elif source[ 'type' ] == 'place_citation' and source[ 'url' ]:
				st.markdown( f"Google Maps · [{source[ 'title' ]}]({source[ 'url' ]})" )
			else:
				citations.append( source )
		if citations:
			with st.expander( label='Grounding Sources', icon='🔎', expanded=False, width='stretch' ):
				for source in citations:
					title = source[ 'title' ] or source[ 'url' ] or source[ 'files_id' ]
					if source[ 'url' ]:
						st.markdown( f"- [{title}]({source[ 'url' ]})" )
					elif title:
						st.markdown( f'- {title}' )
					if source[ 'snippet' ]:
						st.caption( source[ 'snippet' ] )
	except Exception as e:
		exception = Error( e )
		exception.module = 'app'
		exception.cause = 'Text'
		exception.method = 'display_grounding_sources( sources: List[ Dict[ str, Any ] ] ) -> None'
		Logger( ).write( exception )
		raise exception

def resolve_gemini_api_key( ) -> Optional[ str ]:
	"""Resolve gemini api key.
    
    Purpose:
        Supports the Jeni Streamlit application by executing the resolve gemini api key
        workflow. The function coordinates local state, input validation, and downstream helper
        calls needed by the surrounding application mode.
    
    Returns:
        Result produced by the operation.
    """
	return (st.session_state.get( 'gemini_api_key' ) or st.session_state.get( 'google_api_key' )
		or cfg.GEMINI_API_KEY or cfg.GOOGLE_API_KEY)

def apply_gemini_runtime_config( ) -> None:
	"""Bind configuration to the current Streamlit execution.

	Purpose:
		Keep session overrides separate from process credentials and Cloud Storage defaults.

	Returns:
		None: Updates the current execution context.
	"""
	cfg.SESSION_GEMINI_KEY.set( resolve_gemini_api_key( ) )
	cfg.SESSION_PROJECT.set( st.session_state.get( 'google_cloud_project_id' ) or cfg.GOOGLE_CLOUD_PROJECT_ID )

# ----------- RESPONSE/CHAT UTILITIES ------------

def extract_response_text( response: object ) -> str:
	"""Extract response text.
    
    Purpose:
        Extracts response text for downstream application use. The function normalizes provider
        or file-system data into a stable shape that the Streamlit interface and helper
        workflows can consume safely.
    
    Args:
        response (object): Response value used by this workflow.
    
    Returns:
        Value produced by the operation for display or downstream processing.
    """
	if response is None:
		return ""
	
	output = getattr( response, 'output', None )
	if not output or not isinstance( output, list ):
		return ''
	
	text_chunks: list[ str ] = [ ]
	
	for item in output:
		if not hasattr( item, 'type' ):
			continue
		
		if item.type == 'message':
			content = getattr( item, 'content', None )
			if not content or not isinstance( content, list ):
				continue
			
			for part in content:
				if getattr( part, 'type', None ) == 'output_text':
					text = getattr( part, 'text', "" )
					if text:
						text_chunks.append( text )
	
	return "".join( text_chunks ).strip( )

def encode_image_base64( path: str ) -> str:
	"""Encode image base64.
    
    Purpose:
        Supports the Jeni Streamlit application by executing the encode image base64 workflow.
        The function coordinates local state, input validation, and downstream helper calls
        needed by the surrounding application mode.
    
    Args:
        path (str): Path value used by this workflow.
    
    Returns:
        Result produced by the operation.
    """
	data = Path( path ).read_bytes( )
	return base64.b64encode( data ).decode( "utf-8" )

def normalize_text( text: str ) -> str:
	"""Normalize text.
    
    Purpose:
        Normalizes text into a predictable application value. The function standardizes
        optional, user-entered, or provider-derived input before it is used by later processing
        steps.
    
    Args:
        text (str): Text value used by this workflow.
    
    Returns:
        Value produced by the operation for display or downstream processing.
    """
	if not text:
		return ""
	
	# Lowercase
	text = text.lower( )
	
	# Remove punctuation except . ! ?
	text = re.sub( r"[^\w\s\.\!\?]", "", text )
	
	# Ensure single space after sentence delimiters
	text = re.sub( r"([.!?])\s*", r"\1 ", text )
	
	# Normalize whitespace
	text = re.sub( r"\s+", " ", text ).strip( )
	
	return text

def chunk_text( text: str, max_tokens: int=400, overlap: int=0 ) -> list[ str ]:
	"""Split text into bounded token windows.

	Purpose:
		Use the application token encoding and keep UTF-8 characters intact.

	Args:
		text: Normalized source text.
		max_tokens: Window limit. Zero keeps the entire document.
		overlap: Shared tokens between windows, adjusted at character boundaries.

	Returns:
		Ordered text segments.
	"""
	if not text:
		return [ ]
	if not max_tokens:
		return [ text ]
	if not 0 <= overlap < max_tokens:
		raise ValueError( 'Overlap must be smaller than the chunk size.' )

	encoding = tiktoken.get_encoding( 'cl100k_base' )
	tokens = encoding.encode_ordinary( text )
	chunks = [ ]
	start = 0
	while start < len( tokens ):
		end = min( start + max_tokens, len( tokens ) )
		while end > start:
			try:
				chunk = encoding.decode( tokens[ start:end ], errors='strict' )
				if len( encoding.encode_ordinary( chunk ) ) <= max_tokens:
					break
			except UnicodeDecodeError:
				pass
			end -= 1
		if end == start:
			raise ValueError( 'Increase the chunk size to fit a complete character.' )
		chunks.append( chunk )
		if end == len( tokens ):
			break
		start = max( start + 1, end - overlap )
		while start < end and encoding.decode_single_token_bytes( tokens[ start ] )[ 0 ] & 0xC0 == 0x80:
			start += 1
	return chunks


def cosine_sim( a: np.ndarray, b: np.ndarray ) -> float:
	"""Cosine sim.
    
    Purpose:
        Supports the Jeni Streamlit application by executing the cosine sim workflow. The
        function coordinates local state, input validation, and downstream helper calls needed
        by the surrounding application mode.
    
    Args:
        a (np.ndarray): A value used by this workflow.
        b (np.ndarray): B value used by this workflow.
    
    Returns:
        Result produced by the operation.
    """
	denom = np.linalg.norm( a ) * np.linalg.norm( b )
	return float( np.dot( a, b ) / denom ) if denom else 0.0

def sanitize_markdown( text: str ) -> str:
	"""Sanitize markdown.
    
    Purpose:
        Supports the Jeni Streamlit application by executing the sanitize markdown workflow. The
        function coordinates local state, input validation, and downstream helper calls needed
        by the surrounding application mode.
    
    Args:
        text (str): Text value used by this workflow.
    
    Returns:
        Result produced by the operation.
    """
	# Remove bold markers
	text = re.sub( r"\*\*(.*?)\*\*", r"\1", text )
	# Optional: remove italics
	text = re.sub( r"\*(.*?)\*", r"\1", text )
	return text

def init_state( ) -> None:
	"""Init state.
    
    Purpose:
        Supports the Jeni Streamlit application by executing the init state workflow. The
        function coordinates local state, input validation, and downstream helper calls needed
        by the surrounding application mode.
    """
	if 'chat_history' not in st.session_state:
		st.session_state.chat_history = [ ]
	
	if 'chat_messages' not in st.session_state:
		st.session_state.chat_messages = [ ]
	
	if 'execution_mode' not in st.session_state:
		st.session_state.execution_mode = 'Standard'
	
	for k in ('audio_system_instructions', 'image_system_instructions',
		'docqna_system_instructions', 'text_system_instructions'):
		st.session_state.setdefault( k, "" )

def reset_state( ) -> None:
	"""Reset state.
    
    Purpose:
        Resets application state for the reset state operation. The function clears selected
        Streamlit session-state values so the related workflow can start from a clean baseline.
    """
	st.session_state.chat_history = [ ]
	st.session_state.last_answer = ''
	st.session_state.last_sources = [ ]
	st.session_state.last_analysis = { 'tables': [ ], 'files': [ ], 'text': [ ], }

def normalize( obj ):
	"""Normalize.
    
    Purpose:
        Normalizes normalize into a predictable application value. The function standardizes
        optional, user-entered, or provider-derived input before it is used by later processing
        steps.
    
    Args:
        obj (Any): Obj value used by this workflow.
    
    Returns:
        Value produced by the operation for display or downstream processing.
    """
	if obj is None or isinstance( obj, (str, int, float, bool) ):
		return obj
	
	if isinstance( obj, dict ):
		return { k: normalize( v ) for k, v in obj.items( ) }
	
	if isinstance( obj, (list, tuple, set) ):
		return [ normalize( v ) for v in obj ]
	if hasattr( obj, 'model_dump' ):
		try:
			return obj.model_dump( )
		except Exception as _logged_exception:
			try:
				error = Error( _logged_exception )
				error.module = 'app'
				error.cause = 'normalize'
				error.method = 'normalize( obj: Any )'
				Logger( ).write( error )
			except Exception:
				pass
			return str( obj )
	return str( obj )

def extract_sources( response: Any ) -> List[ Dict[ str, Any ] ]:
	"""Extract sources.
    
    Purpose:
        Extracts sources for downstream application use. The function normalizes provider or
        file-system data into a stable shape that the Streamlit interface and helper workflows
        can consume safely.
    
    Args:
        response (Any): Response value used by this workflow.
    
    Returns:
        Value produced by the operation for display or downstream processing.
    """
	sources: List[ Dict[ str, Any ] ] = [ ]
	
	if response is None:
		return sources
	
	output = getattr( response, 'output', None )
	if not isinstance( output, list ):
		return sources
	
	for item in output:
		if item is None:
			continue
		
		t = getattr( item, 'type', None )
		
		# ------------------------------------------------
		# Web search
		# ------------------------------------------------
		if t == 'web_search_call':
			action = getattr( item, 'action', None )
			raw = getattr( action, 'sources', None ) if action else None
			
			if not isinstance( raw, (list, tuple) ):
				continue
			
			for src in raw:
				s = normalize( src )
				if not isinstance( s, dict ):
					continue
				
				sources.append( { 'title': s.get( 'title' ), 'snippet': s.get( 'snippet' ),
					'url': s.get( 'url' ), 'files_id': None, } )
		
		# ------------------------------------------------
		# File search (vector store)
		# ------------------------------------------------
		elif t == 'file_search_call':
			raw = getattr( item, 'results', None )
			
			if not isinstance( raw, (list, tuple) ):
				continue
			
			for r in raw:
				s = normalize( r )
				if not isinstance( s, dict ):
					continue
				
				sources.append(
					{ 'title': s.get( 'file_name' ) or s.get( 'title' ), 'snippet': s.get(
						'text' ),
						'url': None, 'files_id': s.get( 'files_id' ), } )
	
	return sources

def save_temp( upload ) -> str | None:
	"""Save temp.
    
    Purpose:
        Updates application state or persistent storage for the save temp operation. The
        function performs the requested mutation while keeping database and session-state
        handling centralized.
    
    Args:
        upload (Any): Upload value used by this workflow.
    
    Returns:
        Result produced by the operation.
    """
	if upload is None:
		return None
	
	try:
		_, ext = os.path.splitext( upload.name )
		ext = ext or ""
		with tempfile.NamedTemporaryFile( delete=False, suffix=ext ) as tmp:
			tmp.write( upload.getbuffer( ) )
			tmp_path = tmp.name
		
		return tmp_path
	except Exception as _logged_exception:
		try:
			error = Error( _logged_exception )
			error.module = 'app'
			error.cause = 'save_temp'
			error.method = 'save_temp( upload: Any )'
			Logger( ).write( error )
		except Exception:
			pass
		return None

def build_intent_prefix( mode: str ) -> str:
	"""Build intent prefix.
    
    Purpose:
        Builds intent prefix for the active workflow. The function assembles validated inputs,
        session-state values, and derived context into the structure expected by the next
        processing stage.
    
    Args:
        mode (str): Mode value used by this workflow.
    
    Returns:
        Value produced by the operation for display or downstream processing.
    """
	if mode == 'Guidance Only':
		return ('[ANALYST INTENT]\n'
		        'Respond using authoritative policy and guidance only. '
		        'Do not perform financial computation.\n\n')
	if mode == 'Analysis Only':
		return ('[ANALYST INTENT]\n'
		        'Respond using financial analysis and computation only. '
		        'Minimize policy citation.\n\n')
	return ''

def format_results( results ):
	"""Format results.
    
    Purpose:
        Supports the Jeni Streamlit application by executing the format results workflow. The
        function coordinates local state, input validation, and downstream helper calls needed
        by the surrounding application mode.
    
    Args:
        results (Any): Results value used by this workflow.
    
    Returns:
        Result produced by the operation.
    """
	formatted_results = ''
	for result in results.data:
		formatted_result = f"<li> '{result.name}'"
		formatted_results += formatted_result + "</li>"
	return f"<p>{formatted_results}</p>"

def count_tokens( text: str ) -> int:
	"""Count tokens.
    
    Purpose:
        Computes tokens for use by the active workflow. The function performs deterministic
        calculation and returns a stable value for display or downstream logic.
    
    Args:
        text (str): Text value used by this workflow.
    
    Returns:
        Value produced by the operation for display or downstream processing.
    """
	encoding = tiktoken.get_encoding( 'cl100k_base' )
	num_tokens = len( encoding.encode_ordinary( text ) )
	return num_tokens

# ------------ TEXT UTILITIES -----------------

def convert_xml( text: str ) -> str:
	"""Convert xml.
    
    Purpose:
        Supports the Jeni Streamlit application by executing the convert xml workflow. The
        function coordinates local state, input validation, and downstream helper calls needed
        by the surrounding application mode.
    
    Args:
        text (str): Text value used by this workflow.
    
    Returns:
        Result produced by the operation.
    """
	markdown_blocks: List[ str ] = [ ]
	for match in cfg.XML_BLOCK_PATTERN.finditer( text ):
		raw_tag: str = match.group( 'tag' )
		body: str = match.group( 'body' ).strip( )
		
		# Humanize tag name for Markdown heading
		heading: str = raw_tag.replace( '_', ' ' ).replace( '-', ' ' ).title( )
		markdown_blocks.append( f'## {heading}' )
		if body:
			markdown_blocks.append( body )
	return "\n\n".join( markdown_blocks )

def convert_markdown( text: Any ) -> str:
	"""Convert markdown.
    
    Purpose:
        Supports the Jeni Streamlit application by executing the convert markdown workflow. The
        function coordinates local state, input validation, and downstream helper calls needed
        by the surrounding application mode.
    
    Args:
        text (Any): Text value used by this workflow.
    
    Returns:
        Result produced by the operation.
    """
	if not isinstance( text, str ) or not text.strip( ):
		return ""
	
	# Normalize newlines
	src = text.replace( "\r\n", "\n" ).replace( "\r", "\n" )
	htag_pattern = re.compile( r"<h([1-6])>(.*?)</h\1>", flags=re.IGNORECASE | re.DOTALL )
	md_heading_pattern = re.compile( r"^(#{1,6})[ \t]+(.+?)[ \t]*$", flags=re.MULTILINE )
	
	# ------------------------------------------------------------------
	# Direction detection
	# ------------------------------------------------------------------
	contains_htags = bool( htag_pattern.search( src ) )
	
	# ------------------------------------------------------------------
	# XML-like heading tags -> Markdown headings
	# ------------------------------------------------------------------
	if contains_htags:
		def _htag_to_md( match: re.Match ) -> str:
			level = int( match.group( 1 ) )
			content = match.group( 2 ).strip( )
			
			# Preserve inner newlines safely by collapsing interior whitespace
			# while keeping content readable.
			content = re.sub( r"[ \t]+\n", "\n", content )
			content = re.sub( r"\n[ \t]+", "\n", content )
			
			return f"{'#' * level} {content}"
		
		out = htag_pattern.sub( _htag_to_md, src )
		return out.strip( )
	
	# ------------------------------------------------------------------
	# Markdown headings -> XML-like heading tags
	# ------------------------------------------------------------------
	def _md_to_htag( match: re.Match ) -> str:
		hashes = match.group( 1 )
		content = match.group( 2 ).strip( )
		level = len( hashes )
		return f"<h{level}>{content}</h{level}>"
	
	out = md_heading_pattern.sub( _md_to_htag, src )
	return out.strip( )

def inject_response_css( ) -> None:
	"""Inject response css.
    
    Purpose:
        Renders or applies inject response css behavior in the Streamlit user interface. The
        function centralizes presentation logic so visual output remains consistent across the
        application.
    """
	st.markdown( """
        <style>
        /* Chat message text */
        .stChatMessage p {
            color: rgb(220, 220, 220);
            font-size: 1rem;
            line-height: 1.6;
        }

        /* Headings inside chat responses */
        .stChatMessage h1 {
            color: rgb(0, 120, 252); /* DoD Blue */
            font-size: 1.6rem;
        }

        .stChatMessage h2 {
            color: rgb(0, 120, 252);
            font-size: 1.35rem;
        }

        .stChatMessage h3 {
            color: rgb(0, 120, 252);
            font-size: 1.15rem;
        }
        
        .stChatMessage a {
            color: rgb(0, 120, 252); /* DoD Blue */
            text-decoration: underline;
        }
        
        .stChatMessage a:hover {
            color: rgb(80, 160, 255);
        }

        </style>
        """, unsafe_allow_html=True )

def style_subheaders( ) -> None:
	"""Style subheaders.
    
    Purpose:
        Renders or applies style subheaders behavior in the Streamlit user interface. The
        function centralizes presentation logic so visual output remains consistent across the
        application.
    """
	st.markdown( """
        <style>
        div[data-testid="stMarkdownContainer"] h2,
        div[data-testid="stMarkdownContainer"] h3,
        div[data-testid="stChatMessage"] div[data-testid="stMarkdownContainer"] h2,
        div[data-testid="stChatMessage"] div[data-testid="stMarkdownContainer"] h3 {
            color: rgb(0, 120, 252) !important;
        }
        </style>
        """, unsafe_allow_html=True, )

def save_message( role: str, content: str ) -> None:
	"""Save message.
    
    Purpose:
        Updates application state or persistent storage for the save message operation. The
        function performs the requested mutation while keeping database and session-state
        handling centralized.
    
    Args:
        role (str): Role value used by this workflow.
        content (str): Content value used by this workflow.
    """
	with sqlite3.connect( cfg.DB_PATH ) as conn:
		conn.execute( 'INSERT INTO chat_history (role, content) VALUES (?, ?)', (role, content) )

def load_history( ) -> List[ Tuple[ str, str ] ]:
	"""Load history.
    
    Purpose:
        Retrieves load history data for the current workflow. The function isolates lookup logic
        and returns normalized values that can be displayed, processed, or passed into other
        helpers.
    
    Returns:
        Value produced by the operation for display or downstream processing.
    """
	with sqlite3.connect( cfg.DB_PATH ) as conn:
		return conn.execute( 'SELECT role, content FROM chat_history ORDER BY id' ).fetchall( )

def clear_history( ) -> None:
	"""Clear history.
    
    Purpose:
        Resets application state for the clear history operation. The function clears selected
        Streamlit session-state values so the related workflow can start from a clean baseline.
    """
	with sqlite3.connect( cfg.DB_PATH ) as conn:
		conn.execute( "DELETE FROM chat_history" )

def reset_files_tool_settings( ) -> None:
	"""Reset Files tool settings.
	
	Purpose:
	    Removes the Files Mode tool-setting widget values and their derived state
	    before Streamlit instantiates the controls during the subsequent rerun.
	
	Returns:
	    None: This function updates Streamlit session state through side effects.
	"""
	for key in [ 'files_max_calls', 'files_tool_choice', 'files_include', 'files_tools',
		'files_domains', 'files_domains_input', 'files_background' ]:
		st.session_state.pop( key, None )

# ----------  DOCQNA UTILITIES ----------

def extract_text_from_bytes( file_bytes: bytes ) -> str:
	"""Extract text from bytes.
    
    Purpose:
        Extracts text from bytes for downstream application use. The function normalizes
        provider or file-system data into a stable shape that the Streamlit interface and helper
        workflows can consume safely.
    
    Args:
        file_bytes (bytes): File bytes value used by this workflow.
    
    Returns:
        Value produced by the operation for display or downstream processing.
    """
	try:
		import fitz  # PyMuPDF
		
		doc = fitz.open( stream=file_bytes, filetype="pdf" )
		text = ""
		for page in doc:
			text += page.get_text( )
		return text.strip( )
	
	except Exception as _logged_exception:
		try:
			error = Error( _logged_exception )
			error.module = 'app'
			error.cause = 'extract_text_from_bytes'
			error.method = 'extract_text_from_bytes( file_bytes: bytes )'
			Logger( ).write( error )
		except Exception:
			pass
		try:
			return file_bytes.decode( errors="ignore" )
		except Exception as _logged_exception:
			try:
				error = Error( _logged_exception )
				error.module = 'app'
				error.cause = 'extract_text_from_bytes'
				error.method = 'extract_text_from_bytes( file_bytes: bytes )'
				Logger( ).write( error )
			except Exception:
				pass
			return ""

def on_stream_chunk( chunk: str ) -> None:
	"""Render incremental text in the current response placeholder.

	Args:
		chunk: Text delta from the active Gemini interaction.

	Returns:
		None. The completed response replaces the accumulated preview.
	"""
	if chunk:
		stream_buffer.append( chunk )
		stream_placeholder.markdown( ''.join( stream_buffer ) + '▌' )

def route_document_query( prompt: str ) -> str:
	"""Route a Document Q&A request through Gemini.

	Purpose:
		Builds a retrieval-augmented prompt from the active document, resolves the current
		Document Q&A model and inference settings, submits the request through the Gemini
		Interactions wrapper, updates token usage, and returns normalized response text.

	Args:
		prompt (str): User question or document-summary instruction.

	Returns:
		str: Generated answer grounded in the active document context.

	Raises:
		Error: Raised when validation, document retrieval, Gemini execution, response
			normalization, or token accounting fails.
		ValueError: Raised when ``prompt``, the retrieval-augmented input, or the selected model
			is missing.
	"""
	try:
		throw_if( 'prompt', prompt )
		user_input = build_document_user_input( prompt )
		throw_if( 'user_input', user_input )
		model = str( st.session_state.get( 'docqna_model', '' ) or '' ).strip( )
		throw_if( 'model', model )
		max_tokens = int( st.session_state.get( 'docqna_max_tokens', 0 ) )
		system_instructions = str(
			st.session_state.get( 'docqna_system_instructions', '', ) or '' ).strip( )
		reasoning = str( st.session_state.get( 'docqna_reasoning', '' ) or '' ).strip( )
		response_format = str(
			st.session_state.get( 'docqna_response_format', '', ) or '' ).strip( )
		stream = st.session_state.get( 'docqna_stream', False )
		stops = [ item.strip( ) for item in st.session_state.get( 'docqna_stops', '' ).split( ',' )
			if item.strip( ) ]
		
		modalities = st.session_state.get( 'docqna_modalities', [ ], )
		if not isinstance( modalities, list ):
			modalities = [ ]
		
		context = st.session_state.get( 'docqna_gemini_history', [ ] )
		if not isinstance( context, list ):
			context = [ ]
		
		if not context:
			context = st.session_state.get( 'docqna_messages', [ ] )
			if not isinstance( context, list ):
				context = [ ]
			if context:
				context = context[ :-1 ]
		
		chat = Chat( )
		response = chat.generate_text( prompt=user_input, model=model, number=1,
			max_tokens=max_tokens, stops=stops,
			instruct=system_instructions, response_format=response_format, tools=[ ],
			tool_choice=None, reasoning=reasoning, modalities=modalities,
			media_resolution='', context=context, content='', urls=[ ], max_urls=0,
			response_schema='', safety_profile='', file_search_store_names=[ ], stream=stream,
			stream_handler=on_stream_chunk if stream else None )
		
		if response is None:
			raise ValueError( 'Gemini returned no Document Q&A response.' )
		
		answer = str( response ).strip( )
		if not answer:
			raise ValueError( 'Gemini returned an empty Document Q&A response.' )
		
		st.session_state[ 'docqna_gemini_history' ] = chat.get_structured_history( )
		update_counters( getattr( chat, 'response', None ) )
		return answer
	
	except Exception as e:
		exception = Error( e )
		exception.module = 'app'
		exception.cause = 'route_document_query'
		exception.method = 'route_document_query( prompt: str ) -> str'
		Logger( ).write( exception )
		raise exception

def summarize_active_document( ) -> str:
	"""Summarize active document.
    
    Purpose:
        Supports the Jeni Streamlit application by executing the summarize active document
        workflow. The function coordinates local state, input validation, and downstream helper
        calls needed by the surrounding application mode.
    
    Returns:
        Value produced by the operation for display or downstream processing.
    """
	summary_prompt = """
        Provide a clear, structured summary of this document.
        Include:
        - Purpose
        - Key themes
        - Major conclusions
        - Important data points (if any)
        - Policy implications (if applicable)
        
        Be precise and concise.
        """
	
	return route_document_query( summary_prompt.strip( ) )

def compute_fingerprint( active_docs: List[ str ], doc_bytes: Dict[ str, bytes ] ) -> str:
	"""Compute fingerprint.
    
    Purpose:
        Computes fingerprint for use by the active workflow. The function performs deterministic
        calculation and returns a stable value for display or downstream logic.
    
    Args:
        active_docs (List[str]): Active docs value used by this workflow.
        doc_bytes (Dict[str, bytes]): Doc bytes value used by this workflow.
    
    Returns:
        Value produced by the operation for display or downstream processing.
    """
	h = hashlib.sha256( )
	for name in sorted( active_docs ):
		b = doc_bytes.get( name, b'' )
		h.update( name.encode( 'utf-8', errors='ignore' ) )
		h.update( len( b ).to_bytes( 8, 'little', signed=False ) )
		h.update( hashlib.sha256( b ).digest( ) )
	return h.hexdigest( )

def extract_text( file_bytes: bytes ) -> str:
	"""Extract text.
    
    Purpose:
        Extracts text for downstream application use. The function normalizes provider or
        file-system data into a stable shape that the Streamlit interface and helper workflows
        can consume safely.
    
    Args:
        file_bytes (bytes): File bytes value used by this workflow.
    
    Returns:
        Value produced by the operation for display or downstream processing.
    """
	if not file_bytes:
		return ''
	
	try:
		with fitz.open( stream=file_bytes, filetype='pdf' ) as doc:
			return '\n'.join( page.get_text( 'text' ) for page in doc ).strip( )
	except Exception as _logged_exception:
		try:
			error = Error( _logged_exception )
			error.module = 'app'
			error.cause = 'extract_text'
			error.method = 'extract_text( file_bytes: bytes )'
			Logger( ).write( error )
		except Exception:
			pass
		return ''

def load_sqlite_vec( conn: sqlite3.Connection ) -> bool:
	"""Load sqlite vec.
    
    Purpose:
        Retrieves load sqlite vec data for the current workflow. The function isolates lookup
        logic and returns normalized values that can be displayed, processed, or passed into
        other helpers.
    
    Args:
        conn (sqlite3.Connection): Conn value used by this workflow.
    
    Returns:
        Boolean result indicating whether the requested condition or setup step succeeded.
    """
	try:
		conn.enable_load_extension( True )
		try:
			sqlite_vec.load( conn )
		finally:
			conn.enable_load_extension( False )
		return True
	except Exception as _logged_exception:
		try:
			error = Error( _logged_exception )
			error.module = 'app'
			error.cause = 'load_sqlite_vec'
			error.method = 'load_sqlite_vec( conn: sqlite3.Connection )'
			Logger( ).write( error )
		except Exception:
			pass
		return False

def ensure_schema( dim: int, conn: sqlite3.Connection ) -> bool:
	"""Ensure schema.
    
    Purpose:
        Supports the Jeni Streamlit application by executing the ensure schema workflow. The
        function coordinates local state, input validation, and downstream helper calls needed
        by the surrounding application mode.
    
    Args:
        dim (int): Number of coordinates in each document vector.
        conn (sqlite3.Connection): Session-local index connection.
    
    Returns:
        Boolean result indicating whether the requested condition or setup step succeeded.
    """
	try:
		ok = load_sqlite_vec( conn )
		if not ok:
			return False
		
		cur = conn.cursor( )
		cur.execute( f'''
            CREATE VIRTUAL TABLE IF NOT EXISTS docqna_vec
            USING vec0(
                embedding float[{int( dim )}],
                doc_name TEXT,
                chunk TEXT
            );
            ''' )
		conn.commit( )
		return True
	except Exception as _logged_exception:
		try:
			error = Error( _logged_exception )
			error.module = 'app'
			error.cause = 'ensure_schema'
			error.method = 'ensure_schema( dim: int, conn: sqlite3.Connection )'
			Logger( ).write( error )
		except Exception:
			pass
		return False

def rebuild_index( embedder: SentenceTransformer ) -> None:
	"""Rebuild index.
    
    Purpose:
        Supports the Jeni Streamlit application by executing the rebuild index workflow. The
        function coordinates local state, input validation, and downstream helper calls needed
        by the surrounding application mode.
    
    Args:
        embedder (SentenceTransformer): Embedder value used by this workflow.
    """
	active_docs: List[ str ] = st.session_state.get( 'docqna_active_docs', [ ] )
	doc_bytes: Dict[ str, bytes ] = st.session_state.get( 'doc_bytes', { } )
	
	fp = compute_fingerprint( active_docs, doc_bytes )
	if fp and fp == st.session_state.get( 'docqna_fingerprint', '' ):
		return
	
	st.session_state[ 'docqna_fingerprint' ] = ''
	st.session_state[ 'docqna_chunk_count' ] = 0
	st.session_state[ 'docqna_fallback_rows' ] = [ ]
	dim_value = getattr( embedder, 'get_sentence_embedding_dimension', lambda: 384 )( )
	dim = int( dim_value ) if dim_value else 384
	previous = st.session_state.pop( 'docqna_connection', None )
	if previous is not None:
		previous.close( )
	conn = sqlite3.connect( ':memory:', check_same_thread=False )
	try:
		vec_ready = ensure_schema( dim, conn )
		st.session_state[ 'docqna_vec_ready' ] = vec_ready
		cur = conn.cursor( )
		total_chunks = 0
		fallback_rows: List[ Tuple[ str, str, bytes ] ] = [ ]
		for name in active_docs:
			b = doc_bytes.get( name )
			if not b:
				continue
			
			text = st.session_state.get( 'docqna_text', '' )
			if not text:
				continue
			
			chunks = chunk_text( text )
			if not chunks:
				continue
			
			vecs = embedder.encode( chunks, show_progress_bar=False )
			vecs = np.asarray( vecs, dtype=np.float32 )
			
			for chunk_text_value, v in zip( chunks, vecs ):
				fallback_rows.append( (name, chunk_text_value, v.tobytes( )) )
				if vec_ready:
					cur.execute(
						'INSERT INTO docqna_vec ( embedding, doc_name, chunk ) VALUES ( ?, ?, '
						'? );',
						(v.tobytes( ), name, chunk_text_value) )
			
			total_chunks += int( len( chunks ) )
		
		conn.commit( )
		st.session_state[ 'docqna_chunk_count' ] = total_chunks
		st.session_state[ 'docqna_fallback_rows' ] = fallback_rows
		if total_chunks:
			st.session_state[ 'docqna_fingerprint' ] = fp
			if vec_ready:
				st.session_state[ 'docqna_connection' ] = conn
	
	except Exception as _logged_exception:
		try:
			error = Error( _logged_exception )
			error.module = 'app'
			error.cause = 'rebuild_index'
			error.method = 'rebuild_index( embedder: SentenceTransformer )'
			Logger( ).write( error )
		except Exception:
			pass
		st.session_state[ 'docqna_vec_ready' ] = False
		st.session_state[ 'docqna_fallback_rows' ] = [ ]
		st.session_state[ 'docqna_chunk_count' ] = 0
	finally:
		if st.session_state.get( 'docqna_connection' ) is not conn:
			conn.close( )

def retrieve_chunks( query: str, k: int = 6 ) -> List[ Tuple[ str, str, float ] ]:
	"""Retrieve chunks.
    
    Purpose:
        Supports the Jeni Streamlit application by executing the retrieve chunks workflow. The
        function coordinates local state, input validation, and downstream helper calls needed
        by the surrounding application mode.
    
    Args:
        query (str): Query value used by this workflow.
        k (int): K value used by this workflow.
    
    Returns:
        Value produced by the operation for display or downstream processing.
    """
	if not query or not query.strip( ):
		return [ ]
	
	embedder: SentenceTransformer = load_embedder( )
	rebuild_index( embedder )
	qv = embedder.encode( [ query ], show_progress_bar=False )
	qv = np.asarray( qv, dtype=np.float32 )[ 0 ]
	if st.session_state.get( 'docqna_vec_ready', False ):
		conn = st.session_state[ 'docqna_connection' ]
		try:
			cur = conn.cursor( )
			cur.execute( '''
                         SELECT doc_name, chunk, distance
                         FROM docqna_vec
                         WHERE embedding MATCH ? AND k = ?
                         ORDER BY distance ASC;
			             ''', (qv.tobytes( ), int( k )) )
			rows = cur.fetchall( )
			return [ (r[ 0 ], r[ 1 ], float( r[ 2 ] )) for r in rows ]
		except Exception as _logged_exception:
			try:
				error = Error( _logged_exception )
				error.module = 'app'
				error.cause = 'retrieve_chunks'
				error.method = 'retrieve_chunks( query: str, k: int )'
				Logger( ).write( error )
			except Exception:
				pass
			st.session_state[ 'docqna_vec_ready' ] = False
	
	fallback_rows: List[ Tuple[ str, str, bytes ] ] = st.session_state.get( 'docqna_fallback_rows',
		[ ] )
	results: List[ Tuple[ str, str, float ] ] = [ ]
	for doc_name, chunk_text_value, vec_blob in fallback_rows:
		if not vec_blob:
			continue
		
		v = np.frombuffer( vec_blob, dtype=np.float32 )
		if v.size == 0:
			continue
		
		score = cosine_sim( qv, v )
		results.append( (doc_name, chunk_text_value, float( score )) )
	results.sort( key=lambda r: r[ 2 ], reverse=True )
	return results[ : int( k ) ]

def build_document_user_input( user_query: str, k: int = 6 ) -> str:
	"""Build document user input.
    
    Purpose:
        Builds document user input for the active workflow. The function assembles validated
        inputs, session-state values, and derived context into the structure expected by the
        next processing stage.
    
    Args:
        user_query (str): User query value used by this workflow.
        k (int): K value used by this workflow.
    
    Returns:
        Value produced by the operation for display or downstream processing.
    """
	if not st.session_state.get( 'docqna_active_docs' ):
		raise ValueError( 'Load a document before asking a question.' )
	hits = retrieve_chunks( user_query, k=k )
	context_blocks: List[ str ] = [ ]
	for doc_name, chunk, score in hits:
		if not chunk.strip( ):
			continue
		context_blocks.append( f'[Document: {doc_name}]\n{chunk}'.strip( ) )
	
	context = '\n\n'.join( context_blocks ).strip( )
	if not context:
		raise ValueError( 'No document excerpts were retrieved. Check the document text.' )
	return ( 'Use only the following document excerpts to answer the question. '
		'If they do not contain the answer, say you do not have enough information.\n\n'
		f'{context}\n\nQuestion:\n{user_query}\n\nAnswer:' )

# ----------  DATABASE UTILITIES ----------

def initialize_database( ) -> None:
	"""Initialize the application database.
	
	Purpose:
	    Creates the application database tables and migrates the Prompts table to the
	    authoritative ID, Title, Name, Category, and Text schema while preserving compatible
	    legacy prompt records.
	
	Returns:
	    None: This function creates or updates persistent SQLite database structures.
	
	Raises:
	    Error: Raised when database initialization or Prompts-table migration fails.
	"""
	try:
		Path( 'stores/sqlite' ).mkdir( parents=True, exist_ok=True )
		with sqlite3.connect( cfg.DB_PATH ) as conn:
			# ------------------------------------------------------------------
			# Chat History
			# ------------------------------------------------------------------
			conn.execute( '''
                          CREATE TABLE IF NOT EXISTS "chat_history"
                          (
                              "id"
                              INTEGER
                              PRIMARY
                              KEY
                              AUTOINCREMENT,
                              "role"
                              TEXT,
                              "content"
                              TEXT
                          );
			              ''' )
			
			# ------------------------------------------------------------------
			# Embeddings
			# ------------------------------------------------------------------
			conn.execute( '''
                          CREATE TABLE IF NOT EXISTS "embeddings"
                          (
                              "id"
                              INTEGER
                              PRIMARY
                              KEY
                              AUTOINCREMENT,
                              "chunk"
                              TEXT,
                              "vector"
                              BLOB
                          );
			              ''' )
			
			# ------------------------------------------------------------------
			# Prompts
			# ------------------------------------------------------------------
			prompt_table_exists = conn.execute( '''
                                                SELECT 1
                                                FROM "sqlite_master"
                                                WHERE "type" = 'table'
                                                  AND "name" = 'Prompts';
			                                    ''' ).fetchone( ) is not None
			
			if not prompt_table_exists:
				conn.execute( '''
                              CREATE TABLE "Prompts"
                              (
                                  "ID"       INTEGER NOT NULL UNIQUE,
                                  "Title"    TEXT(80),
                                  "Name"     TEXT(80),
                                  "Category" TEXT(80),
                                  "Text"     TEXT(2040),
                                  PRIMARY KEY ("ID" AUTOINCREMENT)
                              );
				              ''' )
			else:
				existing_schema = conn.execute( 'PRAGMA table_info("Prompts");' ).fetchall( )
				
				existing_columns = [ str( row[ 1 ] ) for row in existing_schema ]
				
				required_columns = [ 'ID', 'Title', 'Name', 'Category', 'Text', ]
				
				schema_requires_migration = (existing_columns != required_columns)
				
				if schema_requires_migration:
					# ----------------------------------------------------------
					# Preserve Legacy Prompt Data
					# ----------------------------------------------------------
					legacy_rows = conn.execute( 'SELECT * FROM "Prompts";' ).fetchall( )
					
					legacy_column_names = [ str( description[ 0 ] ) for description in
						conn.execute( 'SELECT * FROM "Prompts" LIMIT 0;' ).description ]
					
					legacy_records = [ dict( zip( legacy_column_names, row ) ) for row in
						legacy_rows ]
					
					# ----------------------------------------------------------
					# Rebuild Prompts Table
					# ----------------------------------------------------------
					conn.execute( 'DROP TABLE IF EXISTS "Prompts__Migration";' )
					
					conn.execute( '''
                                  CREATE TABLE "Prompts__Migration"
                                  (
                                      "ID"       INTEGER NOT NULL UNIQUE,
                                      "Title"    TEXT(80),
                                      "Name"     TEXT(80),
                                      "Category" TEXT(80),
                                      "Text"     TEXT(2040),
                                      PRIMARY KEY ("ID" AUTOINCREMENT)
                                  );
					              ''' )
					
					for record in legacy_records:
						raw_id = record.get( 'ID' )
						
						try:
							prompt_id = (int( raw_id ) if raw_id is not None and str(
								raw_id ).strip( ) else None)
						except (TypeError, ValueError):
							prompt_id = None
						
						title = str(
							record.get( 'Title', record.get( 'Caption', '' ) ) or '' ).strip( )[
							:80 ]
						
						name = str( record.get( 'Name', '' ) or '' ).strip( )[ :80 ]
						
						category = str( record.get( 'Category', '' ) or '' ).strip( )[ :80 ]
						
						text = str( record.get( 'Text', '' ) or '' ).strip( )[ :2040 ]
						
						if prompt_id is None:
							conn.execute( '''
                                          INSERT INTO "Prompts__Migration"
                                          ("Title",
                                           "Name",
                                           "Category",
                                           "Text")
                                          VALUES (?, ?, ?, ?);
							              ''', (title, name, category, text,) )
						else:
							conn.execute( '''
								INSERT OR REPLACE INTO "Prompts__Migration"
									(
										"ID",
										"Title",
										"Name",
										"Category",
										"Text"
									)
								VALUES (?, ?, ?, ?, ?);
								''', (prompt_id, title, name, category, text,) )
					
					conn.execute( 'DROP TABLE "Prompts";' )
					conn.execute( '''
                                  ALTER TABLE "Prompts__Migration"
                                      RENAME TO "Prompts";
					              ''' )
			
			conn.commit( )
	
	except Exception as e:
		exception = Error( e )
		exception.module = 'app'
		exception.cause = 'initialize_database'
		exception.method = 'initialize_database( ) -> None'
		Logger( ).write( exception )
		raise exception

def create_connection( ) -> sqlite3.Connection:
	"""Create connection.
    
    Purpose:
        Creates or initializes connection used by the application. The function prepares
        persistent state, database structures, or UI resources required by later workflows.
    
    Returns:
        Result produced by the operation.
    """
	return sqlite3.connect( cfg.DB_PATH )

def list_tables( ) -> List[ str ]:
	"""List tables.
    
    Purpose:
        Retrieves list tables data for the current workflow. The function isolates lookup logic
        and returns normalized values that can be displayed, processed, or passed into other
        helpers.
    
    Returns:
        Value produced by the operation for display or downstream processing.
    """
	with create_connection( ) as conn:
		_query = "SELECT name FROM sqlite_master WHERE type='table' ORDER BY name;"
		rows = conn.execute( _query ).fetchall( )
		return [ r[ 0 ] for r in rows ]

def create_schema( table: str ) -> List[ Tuple ]:
	"""Create schema.
    
    Purpose:
        Creates or initializes schema used by the application. The function prepares persistent
        state, database structures, or UI resources required by later workflows.
    
    Args:
        table (str): Table value used by this workflow.
    
    Returns:
        Result produced by the operation.
    """
	with create_connection( ) as conn:
		return conn.execute( f'PRAGMA table_info("{table}");' ).fetchall( )

def read_table( table: str, limit: int = None, offset: int = 0 ) -> pd.DataFrame:
	"""Read table.
    
    Purpose:
        Retrieves read table data for the current workflow. The function isolates lookup logic
        and returns normalized values that can be displayed, processed, or passed into other
        helpers.
    
    Args:
        table (str): Table value used by this workflow.
        limit (int): Limit value used by this workflow.
        offset (int): Offset value used by this workflow.
    
    Returns:
        Value produced by the operation for display or downstream processing.
    """
	if not table:
		return pd.DataFrame( )
	
	query = f'SELECT * FROM "{table}"'
	if limit:
		query += f' LIMIT {int( limit )} OFFSET {int( offset )}'
	
	with create_connection( ) as conn:
		cur = conn.cursor( )
		cur.execute( query )
		
		raw_columns = [ d[ 0 ] for d in (cur.description or [ ]) ]
		rows = cur.fetchall( )
	
	seen: Dict[ str, int ] = { }
	columns: List[ str ] = [ ]
	for col in raw_columns:
		name = str( col )
		if name not in seen:
			seen[ name ] = 0
			columns.append( name )
		else:
			seen[ name ] += 1
			columns.append( f'{name}_{seen[ name ]}' )
	
	def _scalarize( value: Any ) -> Any:
		if value is None or isinstance( value, (str, int, float, bool) ):
			return value
		
		if isinstance( value, bytes ):
			try:
				return value.decode( 'utf-8' )
			except Exception as _logged_exception:
				try:
					error = Error( _logged_exception )
					error.module = 'app'
					error.cause = '_scalarize'
					error.method = '_scalarize( value: Any )'
					Logger( ).write( error )
				except Exception:
					pass
				return value.hex( )
		
		if isinstance( value, (list, tuple, set, dict) ):
			try:
				return str( normalize( value ) )
			except Exception as _logged_exception:
				try:
					error = Error( _logged_exception )
					error.module = 'app'
					error.cause = '_scalarize'
					error.method = '_scalarize( value: Any )'
					Logger( ).write( error )
				except Exception:
					pass
				return str( value )
		
		if hasattr( value, 'model_dump' ):
			try:
				return str( value.model_dump( ) )
			except Exception as _logged_exception:
				try:
					error = Error( _logged_exception )
					error.module = 'app'
					error.cause = '_scalarize'
					error.method = '_scalarize( value: Any )'
					Logger( ).write( error )
				except Exception:
					pass
				return str( value )
		
		return str( value )
	
	normalized_rows: List[ Dict[ str, Any ] ] = [ ]
	for row in rows:
		record: Dict[ str, Any ] = { }
		for idx, col in enumerate( columns ):
			record[ col ] = _scalarize( row[ idx ] )
		normalized_rows.append( record )
	
	return pd.DataFrame( normalized_rows, columns=columns )

def render_table( df: pd.DataFrame ) -> None:
	"""Render table.
    
    Purpose:
        Renders or applies render table behavior in the Streamlit user interface. The function
        centralizes presentation logic so visual output remains consistent across the
        application.
    
    Args:
        df (pd.DataFrame): Df value used by this workflow.
    """
	if df is None:
		st.info( 'No data available.' )
		return
	
	try:
		st.data_editor( df, use_container_width=True )
		return
	except Exception as _logged_exception:
		try:
			error = Error( _logged_exception )
			error.module = 'app'
			error.cause = 'render_table'
			error.method = 'render_table( df: pd.DataFrame )'
			Logger( ).write( error )
		except Exception:
			pass
		pass
	
	fallback_df = df.copy( )
	fallback_df = fallback_df.where( pd.notnull( fallback_df ), '' )
	
	for col in fallback_df.columns:
		fallback_df[ col ] = fallback_df[ col ].map(
			lambda x: x if isinstance( x, (str, int, float, bool) ) or x == '' else str( x ) )
	
	st.markdown( fallback_df.to_html( index=False, escape=True ), unsafe_allow_html=True )

def make_display_safe( df: pd.DataFrame ) -> pd.DataFrame:
	"""Make display safe.
    
    Purpose:
        Supports the Jeni Streamlit application by executing the make display safe workflow. The
        function coordinates local state, input validation, and downstream helper calls needed
        by the surrounding application mode.
    
    Args:
        df (pd.DataFrame): Df value used by this workflow.
    
    Returns:
        DataFrame or transformed object produced by the operation.
    """
	display_df = df.copy( )
	
	for col in display_df.columns:
		display_df[ col ] = display_df[ col ].map( lambda x: '' if x is None else str( x ) )
	
	return display_df

def drop_table( table: str ) -> None:
	"""Drop table.
    
    Purpose:
        Updates application state or persistent storage for the drop table operation. The
        function performs the requested mutation while keeping database and session-state
        handling centralized.
    
    Args:
        table (str): Table value used by this workflow.
    """
	if not table:
		return
	
	with create_connection( ) as conn:
		conn.execute( f'DROP TABLE IF EXISTS "{table}";' )
		conn.commit( )

def create_index( table: str, column: str ) -> None:
	"""Create index.
    
    Purpose:
        Creates or initializes index used by the application. The function prepares persistent
        state, database structures, or UI resources required by later workflows.
    
    Args:
        table (str): Table value used by this workflow.
        column (str): Column value used by this workflow.
    
    Raises:
        ValueError: Raised when validation fails or a required value is missing.
    """
	if not table or not column:
		return
	
	# ------------------------------------------------------------------
	# Validate table exists
	# ------------------------------------------------------------------
	tables = list_tables( )
	if table not in tables:
		raise ValueError( 'Invalid table name.' )
	
	# ------------------------------------------------------------------
	# Validate column exists
	# ------------------------------------------------------------------
	schema = create_schema( table )
	valid_columns = [ col[ 1 ] for col in schema ]
	
	if column not in valid_columns:
		raise ValueError( 'Invalid column name.' )
	
	# ------------------------------------------------------------------
	# Sanitize index name (identifier only)
	# ------------------------------------------------------------------
	safe_index_name = re.sub( r"[^0-9a-zA-Z_]+", "_", f"idx_{table}_{column}" )
	
	# ------------------------------------------------------------------
	# Create index safely (quote identifiers)
	# ------------------------------------------------------------------
	sql = f'CREATE INDEX IF NOT EXISTS "{safe_index_name}" ON "{table}"("{column}");'
	
	with create_connection( ) as conn:
		conn.execute( sql )
		conn.commit( )

def apply_filters( df: pd.DataFrame ) -> pd.DataFrame:
	"""Apply filters.
    
    Purpose:
        Supports the Jeni Streamlit application by executing the apply filters workflow. The
        function coordinates local state, input validation, and downstream helper calls needed
        by the surrounding application mode.
    
    Args:
        df (pd.DataFrame): Df value used by this workflow.
    
    Returns:
        DataFrame or transformed object produced by the operation.
    """
	st.subheader( 'Advanced Filters' )
	conditions = [ ]
	col1, col2, col3 = st.columns( 3 )
	column = col1.selectbox( 'Column', df.columns )
	operator = col2.selectbox( 'Operator', [ '=', '!=', '>', '<', '>=', '<=', 'contains' ] )
	value = col3.text_input( 'Value' )
	if value:
		if operator == '=':
			df = df[ df[ column ] == value ]
		elif operator == '!=':
			df = df[ df[ column ] != value ]
		elif operator == '>':
			df = df[ df[ column ].astype( float ) > float( value ) ]
		elif operator == '<':
			df = df[ df[ column ].astype( float ) < float( value ) ]
		elif operator == '>=':
			df = df[ df[ column ].astype( float ) >= float( value ) ]
		elif operator == '<=':
			df = df[ df[ column ].astype( float ) <= float( value ) ]
		elif operator == 'contains':
			df = df[ df[ column ].astype( str ).str.contains( value ) ]
	
	return df

def create_aggregation( df: pd.DataFrame ):
	"""Create aggregation.
    
    Purpose:
        Creates or initializes aggregation used by the application. The function prepares
        persistent state, database structures, or UI resources required by later workflows.
    
    Args:
        df (pd.DataFrame): Df value used by this workflow.
    """
	st.subheader( 'Aggregation Engine' )
	numeric_cols = df.select_dtypes( include=[ 'number' ] ).columns.tolist( )
	if not numeric_cols:
		st.info( 'No numeric columns available.' )
		return
	
	col = st.selectbox( 'Column', numeric_cols )
	agg = st.selectbox( 'Aggregation', [ 'COUNT', 'SUM', 'AVG', 'MIN', 'MAX', 'MEDIAN' ] )
	if agg == 'COUNT':
		result = df[ col ].count( )
	elif agg == 'SUM':
		result = df[ col ].sum( )
	elif agg == 'AVG':
		result = df[ col ].mean( )
	elif agg == 'MIN':
		result = df[ col ].min( )
	elif agg == 'MAX':
		result = df[ col ].max( )
	elif agg == 'MEDIAN':
		result = df[ col ].median( )
	
	st.metric( 'Result', result )

def create_visualization( df: pd.DataFrame ) -> None:
	"""Create visualization.
    
    Purpose:
        Creates or initializes visualization used by the application. The function prepares
        persistent state, database structures, or UI resources required by later workflows.
    
    Args:
        df (pd.DataFrame): Df value used by this workflow.
    """
	st.subheader( 'Visualization Engine' )
	
	if df is None or df.empty:
		st.info( 'No data available.' )
		return
	
	df_plot = df.copy( )
	for col in df_plot.columns:
		if df_plot[ col ].dtype == object:
			df_plot[ col ] = df_plot[ col ].map( lambda x: '' if x is None else str( x ) )
	
	numeric_cols: List[ str ] = [ ]
	for col in df_plot.columns:
		series_num = pd.to_numeric( df_plot[ col ], errors='coerce' )
		if series_num.notna( ).any( ):
			numeric_cols.append( col )
	
	categorical_cols: List[ str ] = [ col for col in df_plot.columns if col not in numeric_cols ]
	chart = st.selectbox( 'Chart Type',
		[ 'Histogram', 'Bar', 'Line', 'Scatter', 'Box', 'Pie', 'Correlation' ] )
	
	if chart == 'Histogram':
		if not numeric_cols:
			st.info( 'No numeric columns available.' )
			return
		
		col = st.selectbox( 'Column', numeric_cols )
		values = pd.to_numeric( df_plot[ col ], errors='coerce' ).dropna( ).tolist( )
		fig = go.Figure( data=[ go.Histogram( x=values ) ] )
		fig.update_layout( xaxis_title=col, yaxis_title='Count' )
		st.plotly_chart( fig, use_container_width=True )
	
	elif chart == 'Bar':
		if not numeric_cols:
			st.info( 'No numeric columns available.' )
			return
		
		x = st.selectbox( 'X', df_plot.columns )
		y = st.selectbox( 'Y', numeric_cols )
		x_values = df_plot[ x ].astype( str ).tolist( )
		y_values = pd.to_numeric( df_plot[ y ], errors='coerce' ).fillna( 0 ).tolist( )
		fig = go.Figure( data=[ go.Bar( x=x_values, y=y_values ) ] )
		fig.update_layout( xaxis_title=x, yaxis_title=y )
		st.plotly_chart( fig, use_container_width=True )
	
	elif chart == 'Line':
		if not numeric_cols:
			st.info( 'No numeric columns available.' )
			return
		
		x = st.selectbox( 'X', df_plot.columns )
		y = st.selectbox( 'Y', numeric_cols )
		x_values = df_plot[ x ].astype( str ).tolist( )
		y_values = pd.to_numeric( df_plot[ y ], errors='coerce' ).fillna( 0 ).tolist( )
		fig = go.Figure( data=[ go.Scatter( x=x_values, y=y_values, mode='lines' ) ] )
		fig.update_layout( xaxis_title=x, yaxis_title=y )
		st.plotly_chart( fig, use_container_width=True )
	
	elif chart == 'Scatter':
		if len( numeric_cols ) < 2:
			st.info( 'At least two numeric columns are required.' )
			return
		
		x = st.selectbox( 'X', numeric_cols, key='viz_scatter_x' )
		y = st.selectbox( 'Y', numeric_cols, key='viz_scatter_y' )
		x_series = pd.to_numeric( df_plot[ x ], errors='coerce' )
		y_series = pd.to_numeric( df_plot[ y ], errors='coerce' )
		mask = x_series.notna( ) & y_series.notna( )
		x_values = x_series[ mask ].tolist( )
		y_values = y_series[ mask ].tolist( )
		fig = go.Figure( data=[ go.Scatter( x=x_values, y=y_values, mode='markers' ) ] )
		fig.update_layout( xaxis_title=x, yaxis_title=y )
		st.plotly_chart( fig, use_container_width=True )
	
	elif chart == 'Box':
		if not numeric_cols:
			st.info( 'No numeric columns available.' )
			return
		
		col = st.selectbox( 'Column', numeric_cols, key='viz_box_col' )
		values = pd.to_numeric( df_plot[ col ], errors='coerce' ).dropna( ).tolist( )
		fig = go.Figure( data=[ go.Box( y=values, name=col ) ] )
		fig.update_layout( yaxis_title=col )
		st.plotly_chart( fig, use_container_width=True )
	
	elif chart == 'Pie':
		if not categorical_cols:
			st.info( 'No categorical columns available.' )
			return
		
		col = st.selectbox( 'Category Column', categorical_cols )
		counts = df_plot[ col ].astype( str ).value_counts( )
		fig = go.Figure(
			data=[ go.Pie( labels=counts.index.tolist( ), values=counts.values.tolist( ) ) ] )
		st.plotly_chart( fig, use_container_width=True )
	
	elif chart == 'Correlation':
		if len( numeric_cols ) < 2:
			st.info( 'At least two numeric columns are required.' )
			return
		
		corr_df = pd.DataFrame( )
		for col in numeric_cols:
			corr_df[ col ] = pd.to_numeric( df_plot[ col ], errors='coerce' )
		
		corr = corr_df.corr( )
		fig = go.Figure( data=[ go.Heatmap( z=corr.values.tolist( ), x=corr.columns.tolist( ),
			y=corr.index.tolist( ) ) ] )
		st.plotly_chart( fig, use_container_width=True )

def dm_create_table_from_df( table_name: str, df: pd.DataFrame ):
	"""Dm create table from df.
    
    Purpose:
        Supports the Jeni Streamlit application by executing the dm create table from df
        workflow. The function coordinates local state, input validation, and downstream helper
        calls needed by the surrounding application mode.
    
    Args:
        table_name (str): Table name value used by this workflow.
        df (pd.DataFrame): Df value used by this workflow.
    """
	columns = [ ]
	for col in df.columns:
		sql_type = get_sqlite_type( df[ col ].dtype )
		safe_col = col.replace( ' ', '_' )
		columns.append( f'{safe_col} {sql_type}' )
	
	create_stmt = f'CREATE TABLE IF NOT EXISTS {table_name} ({", ".join( columns )});'
	
	with create_connection( ) as conn:
		conn.execute( create_stmt )
		conn.commit( )

def insert_data( table_name: str, df: pd.DataFrame ):
	"""Insert data.
    
    Purpose:
        Updates application state or persistent storage for the insert data operation. The
        function performs the requested mutation while keeping database and session-state
        handling centralized.
    
    Args:
        table_name (str): Table name value used by this workflow.
        df (pd.DataFrame): Df value used by this workflow.
    """
	df = df.copy( )
	df.columns = [ c.replace( ' ', '_' ) for c in df.columns ]
	
	placeholders = ', '.join( [ '?' ] * len( df.columns ) )
	stmt = f'INSERT INTO {table_name} VALUES ({placeholders});'
	with create_connection( ) as conn:
		conn.executemany( stmt, df.values.tolist( ) )
		conn.commit( )

def get_sqlite_type( dtype ) -> str:
	"""Get sqlite type.
    
    Purpose:
        Retrieves get sqlite type data for the current workflow. The function isolates lookup
        logic and returns normalized values that can be displayed, processed, or passed into
        other helpers.
    
    Args:
        dtype (Any): Dtype value used by this workflow.
    
    Returns:
        Value produced by the operation for display or downstream processing.
    """
	dtype_str = str( dtype ).lower( )
	
	# ------------------------------------------------------------------
	# Integer Types (including nullable Int64)
	# ------------------------------------------------------------------
	if 'int' in dtype_str:
		return 'INTEGER'
	
	# ------------------------------------------------------------------
	# Float Types
	# ------------------------------------------------------------------
	if 'float' in dtype_str:
		return 'REAL'
	
	# ------------------------------------------------------------------
	# Boolean
	# ------------------------------------------------------------------
	if 'bool' in dtype_str:
		return 'INTEGER'
	
	# ------------------------------------------------------------------
	# Datetime
	# ------------------------------------------------------------------
	if 'datetime' in dtype_str:
		return 'TEXT'
	
	# ------------------------------------------------------------------
	# Categorical
	# ------------------------------------------------------------------
	if 'category' in dtype_str:
		return 'TEXT'
	
	# ------------------------------------------------------------------
	# Default fallback
	# ------------------------------------------------------------------
	return 'TEXT'

def create_custom_table( table_name: str, columns: list ) -> None:
	"""Create custom table.
    
    Purpose:
        Creates or initializes custom table used by the application. The function prepares
        persistent state, database structures, or UI resources required by later workflows.
    
    Args:
        table_name (str): Table name value used by this workflow.
        columns (list): Columns value used by this workflow.
    
    Raises:
        ValueError: Raised when validation fails or a required value is missing.
    """
	if not table_name:
		raise ValueError( 'Table name required.' )
	
	# Validate identifier
	if not re.match( r"^[A-Za-z_][A-Za-z0-9_]*$", table_name ):
		raise ValueError( 'Invalid table name.' )
	
	col_defs = [ ]
	for col in columns:
		col_name = col[ 'name' ]
		col_type = col[ 'type' ].upper( )
		if not re.match( r"^[A-Za-z_][A-Za-z0-9_]*$", col_name ):
			raise ValueError( f"Invalid column name: {col_name}" )
		
		definition = f'"{col_name}" {col_type}'
		if col[ 'primary_key' ]:
			definition += ' PRIMARY KEY'
			if col[ 'auto_increment' ] and col_type == 'INTEGER':
				definition += ' AUTOINCREMENT'
		
		if col[ "not_null" ]:
			definition += " NOT NULL"
		
		col_defs.append( definition )
	sql = f'CREATE TABLE IF NOT EXISTS "{table_name}" ({", ".join( col_defs )});'
	with create_connection( ) as conn:
		conn.execute( sql )
		conn.commit( )

def is_safe_query( query: str ) -> bool:
	"""Is safe query.
    
    Purpose:
        Evaluates whether safe query meets the application safety or validation criteria. The
        function returns a boolean decision used to guard downstream execution.
    
    Args:
        query (str): Query value used by this workflow.
    
    Returns:
        Boolean result indicating whether the requested condition or setup step succeeded.
    """
	if not query or not isinstance( query, str ):
		return False
	
	q = query.strip( ).lower( )
	
	# ------------------------------------------------------------------
	# Block multiple statements
	# ------------------------------------------------------------------
	if ';' in q[ :-1 ]:
		return False
	
	# ------------------------------------------------------------------
	# Remove SQL comments
	# ------------------------------------------------------------------
	q = re.sub( r"--.*?$", "", q, flags=re.MULTILINE )
	q = re.sub( r"/\*.*?\*/", "", q, flags=re.DOTALL )
	q = q.strip( )
	
	# ------------------------------------------------------------------
	# Allowed starting keywords
	# ------------------------------------------------------------------
	allowed_starts = ('select', 'with', 'explain', 'pragma')
	if not q.startswith( allowed_starts ):
		return False
	
	# ------------------------------------------------------------------
	# Block dangerous keywords anywhere
	# ------------------------------------------------------------------
	blocked_keywords = ('insert ', 'update ', 'delete ', 'drop ', 'alter ', 'create ', 'attach ',
		'detach ', 'vacuum ', 'replace ', 'trigger ')
	
	for keyword in blocked_keywords:
		if keyword in q:
			return False
	
	return True

def create_identifier( name: str ) -> str:
	"""Create identifier.
    
    Purpose:
        Creates or initializes identifier used by the application. The function prepares
        persistent state, database structures, or UI resources required by later workflows.
    
    Args:
        name (str): Name value used by this workflow.
    
    Returns:
        Value produced by the operation for display or downstream processing.
    
    Raises:
        ValueError: Raised when validation fails or a required value is missing.
    """
	if not name or not isinstance( name, str ):
		raise ValueError( 'Invalid Identifier.' )
	
	safe = re.sub( r'[^0-9a-zA-Z_]', '_', name.strip( ) )
	if not re.match( r'^[A-Za-z_]', safe ):
		safe = f'_{safe}'
	
	if not safe:
		raise ValueError( 'Invalid identifier after sanitization.' )
	
	return safe

def get_indexes( table: str ):
	"""Get indexes.
    
    Purpose:
        Retrieves get indexes data for the current workflow. The function isolates lookup logic
        and returns normalized values that can be displayed, processed, or passed into other
        helpers.
    
    Args:
        table (str): Table value used by this workflow.
    
    Returns:
        Value produced by the operation for display or downstream processing.
    """
	with create_connection( ) as conn:
		rows = conn.execute( f'PRAGMA index_list("{table}");' ).fetchall( )
		return rows

def add_column( table: str, column: str, col_type: str ):
	"""Add column.
    
    Purpose:
        Updates application state or persistent storage for the add column operation. The
        function performs the requested mutation while keeping database and session-state
        handling centralized.
    
    Args:
        table (str): Table value used by this workflow.
        column (str): Column value used by this workflow.
        col_type (str): Col type value used by this workflow.
    """
	column = create_identifier( column )
	col_type = col_type.upper( )
	
	with create_connection( ) as conn:
		conn.execute( f'ALTER TABLE "{table}" ADD COLUMN "{column}" {col_type};' )
		conn.commit( )

def rename_column( table_name: str, old_name: str, new_name: str ) -> None:
	"""Rename column.
    
    Purpose:
        Updates application state or persistent storage for the rename column operation. The
        function performs the requested mutation while keeping database and session-state
        handling centralized.
    
    Args:
        table_name (str): Table name value used by this workflow.
        old_name (str): Old name value used by this workflow.
        new_name (str): New name value used by this workflow.
    
    Raises:
        ValueError: Raised when validation fails or a required value is missing.
    """
	if not table_name or not old_name or not new_name:
		return
	
	with create_connection( ) as conn:
		try:
			conn.execute(
				f'ALTER TABLE "{table_name}" RENAME COLUMN "{old_name}" TO "{new_name}";' )
			conn.commit( )
			return
		except Exception as _logged_exception:
			try:
				error = Error( _logged_exception )
				error.module = 'app'
				error.cause = 'rename_column'
				error.method = 'rename_column( table_name: str, old_name: str, new_name: str )'
				Logger( ).write( error )
			except Exception:
				pass
			pass
		
		row = conn.execute( """
                            SELECT sql
                            FROM sqlite_master
                            WHERE type ='table' AND name =?
		                    """, (table_name,) ).fetchone( )
		
		if not row or not row[ 0 ]:
			raise ValueError( "Table definition not found." )
		
		create_sql = row[ 0 ]
		
		indexes = conn.execute( """
                                SELECT sql
                                FROM sqlite_master
                                WHERE type ='index' AND tbl_name=? AND sql IS NOT NULL
		                        """, (table_name,) ).fetchall( )
		
		schema = conn.execute( f'PRAGMA table_info("{table_name}");' ).fetchall( )
		cols = [ r[ 1 ] for r in schema ]
		if old_name not in cols:
			raise ValueError( "Column not found." )
		
		mapped_cols = [ (new_name if c == old_name else c) for c in cols ]
		temp_table = f"{table_name}__rebuild_temp"
		col_defs: List[ str ] = [ ]
		pk_cols = [ r for r in schema if int( r[ 5 ] or 0 ) > 0 ]
		single_pk = len( pk_cols ) == 1
		for row in schema:
			col_name = row[ 1 ]
			col_type = row[ 2 ] or ''
			not_null = int( row[ 3 ] or 0 )
			default_value = row[ 4 ]
			pk = int( row[ 5 ] or 0 )
			out_name = new_name if col_name == old_name else col_name
			col_def = f'"{out_name}" {col_type}'.strip( )
			if not_null:
				col_def += ' NOT NULL'
			
			if default_value is not None:
				col_def += f' DEFAULT {default_value}'
			
			if single_pk and pk == 1:
				col_def += ' PRIMARY KEY'
			
			col_defs.append( col_def )
		
		new_create_sql = f'CREATE TABLE "{temp_table}" ({", ".join( col_defs )});'
		
		old_select = ", ".join( [ f'"{c}"' for c in cols ] )
		new_insert = ", ".join( [ f'"{c}"' for c in mapped_cols ] )
		
		conn.execute( "BEGIN" )
		conn.execute( new_create_sql )
		conn.execute(
			f'INSERT INTO "{temp_table}" ({new_insert}) SELECT {old_select} FROM "{table_name}";' )
		
		conn.execute( f'DROP TABLE "{table_name}";' )
		conn.execute( f'ALTER TABLE "{temp_table}" RENAME TO "{table_name}";' )
		
		for idx in indexes:
			idx_sql = idx[ 0 ]
			if idx_sql:
				idx_sql = idx_sql.replace( f'"{old_name}"', f'"{new_name}"' )
				conn.execute( idx_sql )
		
		conn.commit( )

def create_profile_table( table: str ):
	"""Create profile table.
    
    Purpose:
        Creates or initializes profile table used by the application. The function prepares
        persistent state, database structures, or UI resources required by later workflows.
    
    Args:
        table (str): Table value used by this workflow.
    
    Returns:
        DataFrame or transformed object produced by the operation.
    """
	df = read_table( table )
	profile_rows = [ ]
	total_rows = len( df )
	for col in df.columns:
		series = df[ col ]
		null_count = series.isna( ).sum( )
		distinct_count = series.nunique( dropna=True )
		row = { 'column': col, 'dtype': str( series.dtype ),
			'null_%': round( (null_count / total_rows) * 100, 2 ) if total_rows else 0,
			'distinct_%': round( (distinct_count / total_rows) * 100, 2 ) if total_rows else 0, }
		
		if pd.api.types.is_numeric_dtype( series ):
			row[ 'min' ] = series.min( )
			row[ 'max' ] = series.max( )
			row[ 'mean' ] = series.mean( )
		else:
			row[ 'min' ] = None
			row[ 'max' ] = None
			row[ 'mean' ] = None
		
		profile_rows.append( row )
	
	return pd.DataFrame( profile_rows )

def drop_column( table: str, column: str ):
	"""Drop column.
    
    Purpose:
        Updates application state or persistent storage for the drop column operation. The
        function performs the requested mutation while keeping database and session-state
        handling centralized.
    
    Args:
        table (str): Table value used by this workflow.
        column (str): Column value used by this workflow.
    
    Raises:
        ValueError: Raised when validation fails or a required value is missing.
    """
	if not table or not column:
		raise ValueError( 'Table and column required.' )
	
	with create_connection( ) as conn:
		# ------------------------------------------------------------
		# Fetch original CREATE TABLE statement
		# ------------------------------------------------------------
		row = conn.execute( """
                            SELECT sql
                            FROM sqlite_master
                            WHERE type ='table' AND name =?
		                    """, (table,) ).fetchone( )
		
		if not row or not row[ 0 ]:
			raise ValueError( 'Table definition not found.' )
		
		create_sql = row[ 0 ]
		
		# ------------------------------------------------------------
		# Extract column definitions
		# ------------------------------------------------------------
		open_paren = create_sql.find( "(" )
		close_paren = create_sql.rfind( ")" )
		
		if open_paren == -1 or close_paren == -1:
			raise ValueError( "Malformed CREATE TABLE statement." )
		
		inner = create_sql[ open_paren + 1: close_paren ]
		
		column_defs = [ c.strip( ) for c in inner.split( "," ) ]
		
		# Remove target column
		new_defs = [ ]
		for col_def in column_defs:
			col_name = col_def.split( )[ 0 ].strip( '"' )
			if col_name != column:
				new_defs.append( col_def )
		
		if len( new_defs ) == len( column_defs ):
			raise ValueError( "Column not found." )
		
		# ------------------------------------------------------------
		# Build new CREATE TABLE statement
		# ------------------------------------------------------------
		temp_table = f"{table}_rebuild_temp"
		
		new_create_sql = (f'CREATE TABLE "{temp_table}" (' + ", ".join( new_defs ) + ");")
		
		# ------------------------------------------------------------
		# Begin transaction
		# ------------------------------------------------------------
		conn.execute( "BEGIN" )
		
		conn.execute( new_create_sql )
		
		remaining_cols = [ c.split( )[ 0 ].strip( '"' ) for c in new_defs ]
		
		col_list = ", ".join( [ f'"{c}"' for c in remaining_cols ] )
		
		conn.execute( f'INSERT INTO "{temp_table}" ({col_list}) '
		              f'SELECT {col_list} FROM "{table}";' )
		
		# Preserve indexes
		indexes = conn.execute( """
                                SELECT sql
                                FROM sqlite_master
                                WHERE type ='index' AND tbl_name=? AND sql IS NOT NULL
		                        """, (table,) ).fetchall( )
		
		conn.execute( f'DROP TABLE "{table}";' )
		conn.execute( f'ALTER TABLE "{temp_table}" RENAME TO "{table}";' )
		
		# Recreate indexes
		for idx in indexes:
			idx_sql = idx[ 0 ]
			if column not in idx_sql:
				conn.execute( idx_sql )
		
		conn.commit( )

def rename_table( old_name: str, new_name: str ) -> None:
	"""Rename table.
    
    Purpose:
        Updates application state or persistent storage for the rename table operation. The
        function performs the requested mutation while keeping database and session-state
        handling centralized.
    
    Args:
        old_name (str): Old name value used by this workflow.
        new_name (str): New name value used by this workflow.
    
    Raises:
        ValueError: Raised when validation fails or a required value is missing.
    """
	if not old_name or not new_name:
		return
	
	with create_connection( ) as conn:
		try:
			conn.execute( f'ALTER TABLE "{old_name}" RENAME TO "{new_name}";' )
			conn.commit( )
			return
		except Exception as _logged_exception:
			try:
				error = Error( _logged_exception )
				error.module = 'app'
				error.cause = 'rename_table'
				error.method = 'rename_table( old_name: str, new_name: str )'
				Logger( ).write( error )
			except Exception:
				pass
			pass
		
		row = conn.execute( """
                            SELECT sql
                            FROM sqlite_master
                            WHERE type ='table' AND name =?
		                    """, (old_name,) ).fetchone( )
		
		if not row or not row[ 0 ]:
			raise ValueError( "Table definition not found." )
		
		create_sql = row[ 0 ]
		
		indexes = conn.execute( """
                                SELECT sql
                                FROM sqlite_master
                                WHERE type ='index' AND tbl_name=? AND sql IS NOT NULL
		                        """, (old_name,) ).fetchall( )
		
		open_paren = create_sql.find( "(" )
		if open_paren == -1:
			raise ValueError( "Malformed CREATE TABLE statement." )
		
		temp_name = f"{new_name}__rebuild_temp"
		
		conn.execute( "BEGIN" )
		conn.execute( f'CREATE TABLE "{temp_name}" {create_sql[ open_paren: ]}' )
		cols = [ r[ 1 ] for r in conn.execute( f'PRAGMA table_info("{old_name}");' ).fetchall( ) ]
		col_list = ", ".join( [ f'"{c}"' for c in cols ] )
		conn.execute(
			f'INSERT INTO "{temp_name}" ({col_list}) SELECT {col_list} FROM "{old_name}";' )
		conn.execute( f'DROP TABLE "{old_name}";' )
		conn.execute( f'ALTER TABLE "{temp_name}" RENAME TO "{new_name}";' )
		for idx in indexes:
			idx_sql = idx[ 0 ]
			if idx_sql:
				idx_sql = idx_sql.replace( f'ON "{old_name}"', f'ON "{new_name}"' )
				conn.execute( idx_sql )
		
		conn.commit( )

# ---------- PROMPT ENGINEERING UTILITIES ---------------

def fetch_prompt_categories( db_path: str ) -> List[ str ]:
	"""Retrieve available prompt categories.
	
	Purpose:
	    Returns the distinct, nonempty prompt categories stored in the Prompts table for use
	    by mode-specific System Prompt selectors and Prompt Engineering controls.
	
	Args:
	    db_path (str): Path to the application SQLite database.
	
	Returns:
	    List[str]: Alphabetically ordered prompt-category values.
	
	Raises:
	    Error: Raised when prompt categories cannot be retrieved.
	"""
	try:
		with sqlite3.connect( db_path ) as conn:
			rows = conn.execute( '''
                                 SELECT DISTINCT TRIM("Category")
                                 FROM "Prompts"
                                 WHERE "Category" IS NOT NULL
                                   AND TRIM("Category") <> ''
                                 ORDER BY TRIM("Category") COLLATE NOCASE;
			                     ''' ).fetchall( )
		
		return [ str( row[ 0 ] ).strip( ) for row in rows if
			row and row[ 0 ] is not None and str( row[ 0 ] ).strip( ) ]
	
	except Exception as e:
		exception = Error( e )
		exception.module = 'app'
		exception.cause = 'fetch_prompt_categories'
		exception.method = 'fetch_prompt_categories( db_path: str ) -> List[ str ]'
		Logger( ).write( exception )
		raise exception

def fetch_prompt_records( db_path: str,
	categories: Optional[ List[ str ] ] = None ) -> List[ Dict[ str, Any ] ]:
	"""Retrieve prompt records.
	
	Purpose:
	    Returns normalized prompt records using the authoritative Prompts schema and optionally
	    restricts results to one or more prompt categories.
	
	Args:
	    db_path (str): Path to the application SQLite database.
	    categories (Optional[List[str]]): Categories used to restrict the returned prompts.
	
	Returns:
	    List[Dict[str, Any]]: Prompt records containing ID, Title, Name, Category, and Text.
	
	Raises:
	    Error: Raised when prompt records cannot be retrieved.
	"""
	try:
		normalized_categories = [ str( category ).strip( ) for category in (categories or [ ]) if
			str( category ).strip( ) ]
		
		query = '''
                SELECT "ID",
                       "Title",
                       "Name",
                       "Category",
                       "Text"
                FROM "Prompts" \
		        '''
		
		parameters: List[ Any ] = [ ]
		
		if normalized_categories:
			placeholders = ', '.join( [ '?' ] * len( normalized_categories ) )
			
			query += (f' WHERE "Category" COLLATE NOCASE '
			          f'IN ({placeholders})')
			
			parameters.extend( normalized_categories )
		
		query += '''
			ORDER BY
				COALESCE("Category", '') COLLATE NOCASE,
				COALESCE("Title", '') COLLATE NOCASE,
				"ID";
		'''
		
		with sqlite3.connect( db_path ) as conn:
			conn.row_factory = sqlite3.Row
			rows = conn.execute( query, parameters ).fetchall( )
		
		return [ { 'ID': int( row[ 'ID' ] ), 'Title': str( row[ 'Title' ] or '' ),
			'Name': str( row[ 'Name' ] or '' ), 'Category': str( row[ 'Category' ] or '' ),
			'Text': str( row[ 'Text' ] or '' ), } for row in rows ]
	
	except Exception as e:
		exception = Error( e )
		exception.module = 'app'
		exception.cause = 'fetch_prompt_records'
		exception.method = ('fetch_prompt_records( db_path: str, '
		                    'categories: Optional[ List[ str ] ] = None ) '
		                    '-> List[ Dict[ str, Any ] ]')
		Logger( ).write( exception )
		raise exception

def fetch_prompt_titles( db_path: str,
	categories: Optional[ List[ str ] ] = None ) -> List[ Tuple[ int, str ] ]:
	"""Retrieve prompt identifiers and titles.
	
	Purpose:
	    Returns stable prompt identifiers paired with user-facing titles for use by System
	    Prompt selectboxes.
	
	Args:
	    db_path (str): Path to the application SQLite database.
	    categories (Optional[List[str]]): Categories used to restrict the returned prompts.
	
	Returns:
	    List[Tuple[int, str]]: Prompt ID and Title pairs.
	
	Raises:
	    Error: Raised when prompt identifiers and titles cannot be retrieved.
	"""
	try:
		records = fetch_prompt_records( db_path=db_path, categories=categories )
		
		return [
			(int( record[ 'ID' ] ), str( record[ 'Title' ] or record[ 'Name' ] or record[ 'ID' ] ))
			for record in records ]
	
	except Exception as e:
		exception = Error( e )
		exception.module = 'app'
		exception.cause = 'fetch_prompt_titles'
		exception.method = ('fetch_prompt_titles( db_path: str, '
		                    'categories: Optional[ List[ str ] ] = None ) '
		                    '-> List[ Tuple[ int, str ] ]')
		Logger( ).write( exception )
		raise exception

def fetch_prompt_names( db_path: str, categories: Optional[ List[ str ] ] = None ) -> List[ str ]:
	"""Retrieve user-facing prompt titles.
	
	Purpose:
	    Preserves compatibility with the current System Prompt expanders while returning Title
	    values from the authoritative Prompts schema. Optional category filtering supports the
	    upcoming mode-specific selector replacements.
	
	Args:
	    db_path (str): Path to the application SQLite database.
	    categories (Optional[List[str]]): Categories used to restrict the returned prompts.
	
	Returns:
	    List[str]: User-facing prompt titles.
	
	Raises:
	    Error: Raised when prompt titles cannot be retrieved.
	"""
	try:
		records = fetch_prompt_records( db_path=db_path, categories=categories )
		
		return [ str( record[ 'Title' ] ).strip( ) for record in records if
			str( record[ 'Title' ] ).strip( ) ]
	
	except Exception as e:
		exception = Error( e )
		exception.module = 'app'
		exception.cause = 'fetch_prompt_names'
		exception.method = ('fetch_prompt_names( db_path: str, '
		                    'categories: Optional[ List[ str ] ] = None ) '
		                    '-> List[ str ]')
		Logger( ).write( exception )
		raise exception

def fetch_prompt_text( db_path: str, prompt_reference: Any ) -> Optional[ str ]:
	"""Retrieve prompt text.
	
	Purpose:
	    Retrieves prompt text by stable integer ID while retaining temporary compatibility with
	    existing System Prompt selectors that currently submit a Title string.
	
	Args:
	    db_path (str): Path to the application SQLite database.
	    prompt_reference (Any): Prompt ID or user-facing prompt Title.
	
	Returns:
	    Optional[str]: Prompt text when a matching record exists; otherwise, None.
	
	Raises:
	    Error: Raised when prompt text cannot be retrieved.
	"""
	try:
		if prompt_reference is None:
			return None
		
		with sqlite3.connect( db_path ) as conn:
			if isinstance( prompt_reference, int ):
				row = conn.execute( '''
                                    SELECT "Text"
                                    FROM "Prompts"
                                    WHERE "ID" = ?;
				                    ''', (prompt_reference,) ).fetchone( )
			else:
				reference_text = str( prompt_reference ).strip( )
				
				if not reference_text:
					return None
				
				try:
					prompt_id = int( reference_text )
				except ValueError:
					prompt_id = None
				
				if prompt_id is not None:
					row = conn.execute( '''
                                        SELECT "Text"
                                        FROM "Prompts"
                                        WHERE "ID" = ?;
					                    ''', (prompt_id,) ).fetchone( )
				else:
					row = conn.execute( '''
                                        SELECT "Text"
                                        FROM "Prompts"
                                        WHERE "Title" = ?
                                        ORDER BY "ID" LIMIT 1;
					                    ''', (reference_text,) ).fetchone( )
		
		if not row or row[ 0 ] is None:
			return None
		
		return str( row[ 0 ] )
	
	except Exception as e:
		exception = Error( e )
		exception.module = 'app'
		exception.cause = 'fetch_prompt_text'
		exception.method = ('fetch_prompt_text( db_path: str, prompt_reference: Any ) '
		                    '-> Optional[ str ]')
		Logger( ).write( exception )
		raise exception

def fetch_prompts_df( ) -> pd.DataFrame:
	"""Retrieve prompts as a DataFrame.
	
	Purpose:
	    Returns all prompt records using the authoritative Prompts schema and adds the selection
	    column required by the Prompt Engineering interface.
	
	Returns:
	    pd.DataFrame: Prompt records containing Selected, ID, Title, Name, Category, and Text.
	
	Raises:
	    Error: Raised when the prompt DataFrame cannot be created.
	"""
	try:
		with sqlite3.connect( cfg.DB_PATH ) as conn:
			prompt_df = pd.read_sql_query( '''
                                           SELECT "ID",
                                                  "Title",
                                                  "Name",
                                                  "Category",
                                                  "Text"
                                           FROM "Prompts"
                                           ORDER BY "ID" DESC;
			                               ''', conn )
		
		prompt_df.insert( 0, 'Selected', False )
		return prompt_df
	
	except Exception as e:
		exception = Error( e )
		exception.module = 'app'
		exception.cause = 'fetch_prompts_df'
		exception.method = 'fetch_prompts_df( ) -> pd.DataFrame'
		Logger( ).write( exception )
		raise exception

def fetch_prompt_by_id( prompt_id: int ) -> Optional[ Dict[ str, Any ] ]:
	"""Retrieve a prompt by ID.
	
	Purpose:
	    Returns one normalized prompt record using the authoritative Prompts schema.
	
	Args:
	    prompt_id (int): Primary-key identifier of the prompt to retrieve.
	
	Returns:
	    Optional[Dict[str, Any]]: Matching prompt record or None when no record exists.
	
	Raises:
	    Error: Raised when the prompt cannot be retrieved.
	"""
	try:
		with sqlite3.connect( cfg.DB_PATH ) as conn:
			conn.row_factory = sqlite3.Row
			row = conn.execute( '''
                                SELECT "ID",
                                       "Title",
                                       "Name",
                                       "Category",
                                       "Text"
                                FROM "Prompts"
                                WHERE "ID" = ?;
			                    ''', (prompt_id,) ).fetchone( )
		
		if row is None:
			return None
		
		return { 'ID': int( row[ 'ID' ] ), 'Title': str( row[ 'Title' ] or '' ),
			'Name': str( row[ 'Name' ] or '' ), 'Category': str( row[ 'Category' ] or '' ),
			'Text': str( row[ 'Text' ] or '' ), }
	
	except Exception as e:
		exception = Error( e )
		exception.module = 'app'
		exception.cause = 'fetch_prompt_by_id'
		exception.method = ('fetch_prompt_by_id( prompt_id: int ) '
		                    '-> Optional[ Dict[ str, Any ] ]')
		Logger( ).write( exception )
		raise exception

def fetch_prompt_by_name( name: str ) -> Optional[ Dict[ str, Any ] ]:
	"""Retrieve a prompt by internal name.
	
	Purpose:
	    Returns the first prompt matching the supplied internal Name value using a
	    case-insensitive comparison.
	
	Args:
	    name (str): Internal prompt name.
	
	Returns:
	    Optional[Dict[str, Any]]: Matching prompt record or None when no record exists.
	
	Raises:
	    Error: Raised when the prompt cannot be retrieved.
	"""
	try:
		prompt_name = str( name or '' ).strip( )
		
		if not prompt_name:
			return None
		
		with sqlite3.connect( cfg.DB_PATH ) as conn:
			conn.row_factory = sqlite3.Row
			row = conn.execute( '''
                                SELECT "ID",
                                       "Title",
                                       "Name",
                                       "Category",
                                       "Text"
                                FROM "Prompts"
                                WHERE "Name" = ? COLLATE NOCASE
                                ORDER BY "ID" LIMIT 1;
			                    ''', (prompt_name,) ).fetchone( )
		
		if row is None:
			return None
		
		return { 'ID': int( row[ 'ID' ] ), 'Title': str( row[ 'Title' ] or '' ),
			'Name': str( row[ 'Name' ] or '' ), 'Category': str( row[ 'Category' ] or '' ),
			'Text': str( row[ 'Text' ] or '' ), }
	
	except Exception as e:
		exception = Error( e )
		exception.module = 'app'
		exception.cause = 'fetch_prompt_by_name'
		exception.method = ('fetch_prompt_by_name( name: str ) '
		                    '-> Optional[ Dict[ str, Any ] ]')
		Logger( ).write( exception )
		raise exception

def insert_prompt( data: Dict[ str, Any ] ) -> int:
	"""Insert a prompt.
	
	Purpose:
	    Creates a new prompt using the authoritative Title, Name, Category, and Text fields and
	    returns the generated primary-key identifier.
	
	Args:
	    data (Dict[str, Any]): Prompt values to insert.
	
	Returns:
	    int: Generated prompt ID.
	
	Raises:
	    Error: Raised when prompt validation or insertion fails.
	"""
	try:
		title = str( data.get( 'Title', '' ) or '' ).strip( )[ :80 ]
		name = str( data.get( 'Name', '' ) or '' ).strip( )[ :80 ]
		category = str( data.get( 'Category', '' ) or '' ).strip( )[ :80 ]
		text = str( data.get( 'Text', '' ) or '' ).strip( )[ :2040 ]
		
		if not title:
			raise ValueError( 'Prompt Title is required.' )
		
		if not name:
			raise ValueError( 'Prompt Name is required.' )
		
		if not category:
			raise ValueError( 'Prompt Category is required.' )
		
		if not text:
			raise ValueError( 'Prompt Text is required.' )
		
		with sqlite3.connect( cfg.DB_PATH ) as conn:
			cursor = conn.execute( '''
                                   INSERT INTO "Prompts"
                                   ("Title",
                                    "Name",
                                    "Category",
                                    "Text")
                                   VALUES (?, ?, ?, ?);
			                       ''', (title, name, category, text,) )
			
			conn.commit( )
			prompt_id = int( cursor.lastrowid )
		
		return prompt_id
	
	except Exception as e:
		exception = Error( e )
		exception.module = 'app'
		exception.cause = 'insert_prompt'
		exception.method = ('insert_prompt( data: Dict[ str, Any ] ) -> int')
		Logger( ).write( exception )
		raise exception

def update_prompt( prompt_id: int, data: Dict[ str, Any ] ) -> None:
	"""Update a prompt.
	
	Purpose:
	    Updates the editable Title, Name, Category, and Text values for an existing prompt
	    without modifying its primary-key identifier.
	
	Args:
	    prompt_id (int): Primary-key identifier of the prompt to update.
	    data (Dict[str, Any]): Replacement prompt values.
	
	Returns:
	    None: This function updates the matching database record.
	
	Raises:
	    Error: Raised when prompt validation or update fails.
	"""
	try:
		title = str( data.get( 'Title', '' ) or '' ).strip( )[ :80 ]
		name = str( data.get( 'Name', '' ) or '' ).strip( )[ :80 ]
		category = str( data.get( 'Category', '' ) or '' ).strip( )[ :80 ]
		text = str( data.get( 'Text', '' ) or '' ).strip( )[ :2040 ]
		
		if not title:
			raise ValueError( 'Prompt Title is required.' )
		
		if not name:
			raise ValueError( 'Prompt Name is required.' )
		
		if not category:
			raise ValueError( 'Prompt Category is required.' )
		
		if not text:
			raise ValueError( 'Prompt Text is required.' )
		
		with sqlite3.connect( cfg.DB_PATH ) as conn:
			cursor = conn.execute( '''
                                   UPDATE "Prompts"
                                   SET "Title"    = ?,
                                       "Name"     = ?,
                                       "Category" = ?,
                                       "Text"     = ?
                                   WHERE "ID" = ?;
			                       ''', (title, name, category, text, prompt_id,) )
			
			if cursor.rowcount == 0:
				raise ValueError( f'Prompt ID {prompt_id} was not found.' )
			
			conn.commit( )
	
	except Exception as e:
		exception = Error( e )
		exception.module = 'app'
		exception.cause = 'update_prompt'
		exception.method = ('update_prompt( prompt_id: int, '
		                    'data: Dict[ str, Any ] ) -> None')
		Logger( ).write( exception )
		raise exception

def delete_prompt( prompt_id: int ) -> None:
	"""Delete a prompt.
	
	Purpose:
	    Deletes the prompt identified by the supplied primary-key value.
	
	Args:
	    prompt_id (int): Primary-key identifier of the prompt to delete.
	
	Returns:
	    None: This function deletes the matching database record.
	
	Raises:
	    Error: Raised when the prompt cannot be deleted.
	"""
	try:
		with sqlite3.connect( cfg.DB_PATH ) as conn:
			cursor = conn.execute( '''
                                   DELETE
                                   FROM "Prompts"
                                   WHERE "ID" = ?;
			                       ''', (prompt_id,) )
			
			if cursor.rowcount == 0:
				raise ValueError( f'Prompt ID {prompt_id} was not found.' )
			
			conn.commit( )
	
	except Exception as e:
		exception = Error( e )
		exception.module = 'app'
		exception.cause = 'delete_prompt'
		exception.method = 'delete_prompt( prompt_id: int ) -> None'
		Logger( ).write( exception )
		raise exception

def fetch_prompts_by_category( db_path: str, category: str ) -> List[ Dict[ str, Any ] ]:
	"""Retrieve prompts for one category.
	
	Purpose:
	    Retrieves prompt records whose Category value matches the selected database
	    category. Category comparison is case-insensitive and ignores surrounding
	    whitespace.
	
	Args:
	    db_path (str): Path to the application SQLite database.
	    category (str): Prompt category selected by the user.
	
	Returns:
	    List[Dict[str, Any]]: Matching prompt records ordered by Title and ID.
	
	Raises:
	    Error: Raised when the prompt records cannot be retrieved.
	"""
	try:
		selected_category = str( category or '' ).strip( )
		if not selected_category:
			return [ ]
		
		with sqlite3.connect( db_path ) as conn:
			conn.row_factory = sqlite3.Row
			rows = conn.execute( '''
                                 SELECT "ID",
                                        "Title",
                                        "Name",
                                        "Category",
                                        "Text"
                                 FROM "Prompts"
                                 WHERE TRIM("Category") = ? COLLATE NOCASE
                                 ORDER BY COALESCE(NULLIF(TRIM("Title"), ''), "Name")
                                              COLLATE NOCASE,
                                          "ID";
			                     ''', (selected_category,) ).fetchall( )
		
		return [ { 'ID': int( row[ 'ID' ] ), 'Title': str( row[ 'Title' ] or '' ).strip( ),
			'Name': str( row[ 'Name' ] or '' ).strip( ),
			'Category': str( row[ 'Category' ] or '' ).strip( ),
			'Text': str( row[ 'Text' ] or '' ), } for row in rows ]
	
	except Exception as e:
		exception = Error( e )
		exception.module = 'app'
		exception.cause = 'fetch_prompts_by_category'
		exception.method = ('fetch_prompts_by_category( '
		                    'db_path: str, category: str ) '
		                    '-> List[ Dict[ str, Any ] ]')
		Logger( ).write( exception )
		raise exception

def format_prompt_option( prompt_id: int, prompt_lookup: Dict[ int, Dict[ str, Any ] ] ) -> str:
	"""Format a prompt selector option.
	
	Purpose:
	    Converts a stable prompt ID into the associated user-facing Title. Name and
	    ID values are used as fallbacks when the Title is empty.
	
	Args:
	    prompt_id (int): Prompt primary-key identifier.
	    prompt_lookup (Dict[int, Dict[str, Any]]): Prompt records indexed by ID.
	
	Returns:
	    str: User-facing prompt selector label.
	"""
	record = prompt_lookup.get( int( prompt_id ), { } )
	title = str( record.get( 'Title', '' ) or '' ).strip( )
	
	if title:
		return title
	
	name = str( record.get( 'Name', '' ) or '' ).strip( )
	if name:
		return name
	
	return f'Prompt {prompt_id}'

def load_prompt_into_state( prompt_id_key: str, instruction_key: str ) -> None:
	"""Load a selected prompt into session state.
	
	Purpose:
	    Retrieves the prompt selected through a mode-specific prompt selector and
	    copies its Text value into the corresponding system-instruction control.
	
	Args:
	    prompt_id_key (str): Session-state key containing the selected prompt ID.
	    instruction_key (str): Session-state key receiving the prompt text.
	
	Returns:
	    None: This function updates Streamlit session state.
	
	Raises:
	    Error: Raised when the selected prompt cannot be retrieved.
	"""
	try:
		selected_prompt_id = st.session_state.get( prompt_id_key )
		if selected_prompt_id in (None, ''):
			return
		
		prompt_record = fetch_prompt_by_id( int( selected_prompt_id ) )
		if prompt_record is None:
			raise ValueError( f'Prompt ID {selected_prompt_id} was not found.' )
		
		st.session_state[ instruction_key ] = str( prompt_record.get( 'Text', '' ) or '' )
	
	except Exception as e:
		exception = Error( e )
		exception.module = 'app'
		exception.cause = 'load_prompt_into_state'
		exception.method = ('load_prompt_into_state( '
		                    'prompt_id_key: str, instruction_key: str ) '
		                    '-> None')
		Logger( ).write( exception )
		raise exception

def clear_prompt_state( category_key: str, prompt_id_key: str, instruction_key: str ) -> None:
	"""Clear a system-prompt selection.
	
	Purpose:
	    Clears the selected category, prompt ID, and editable instruction text for
	    one application mode without modifying database records.
	
	Args:
	    category_key (str): Session-state key containing the selected category.
	    prompt_id_key (str): Session-state key containing the selected prompt ID.
	    instruction_key (str): Session-state key containing the instruction text.
	
	Returns:
	    None: This function updates Streamlit session state.
	
	Raises:
	    Error: Raised when session-state values cannot be cleared.
	"""
	try:
		st.session_state[ category_key ] = None
		st.session_state[ prompt_id_key ] = None
		st.session_state[ instruction_key ] = ''
	
	except Exception as e:
		exception = Error( e )
		exception.module = 'app'
		exception.cause = 'clear_prompt_state'
		exception.method = ('clear_prompt_state( '
		                    'category_key: str, prompt_id_key: str, '
		                    'instruction_key: str ) -> None')
		Logger( ).write( exception )
		raise exception

def convert_prompt_state( instruction_key: str ) -> None:
	"""Convert mode-specific system instructions.
	
	Purpose:
	    Converts the specified instruction value between the supported XML prompt
	    blocks and Markdown heading notation.
	
	Args:
	    instruction_key (str): Session-state key containing the instruction text.
	
	Returns:
	    None: This function updates Streamlit session state.
	
	Raises:
	    Error: Raised when the instruction text cannot be converted.
	"""
	try:
		instruction_text = st.session_state.get( instruction_key, '' )
		if not isinstance( instruction_text, str ):
			return
		
		source_text = instruction_text.strip( )
		if not source_text:
			return
		
		if cfg.XML_BLOCK_PATTERN.search( source_text ):
			converted_text = convert_xml( source_text )
		else:
			converted_text = convert_markdown( source_text )
		
		st.session_state[ instruction_key ] = converted_text
	
	except Exception as e:
		exception = Error( e )
		exception.module = 'app'
		exception.cause = 'convert_prompt_state'
		exception.method = ('convert_prompt_state( instruction_key: str ) -> None')
		Logger( ).write( exception )
		raise exception

def normalize_prompt_category( category: str ) -> str:
	"""Normalize a prompt category for policy matching.

	Args:
	    category (str): Category label stored in the Prompts table.

	Returns:
	    str: Normalized category value.
	"""
	value = str( category or '' ).strip( ).casefold( )
	value = re.sub( r'[^a-z0-9]+', ' ', value )
	return re.sub( r'\s+', ' ', value ).strip( )

def prompt_category_matches_policy( category: str, allowed_categories: Tuple[ str, ... ] ) -> bool:
	"""Return whether a database category is permitted by a mode policy.

	Args:
	    category (str): Category label retrieved from the database.
	    allowed_categories (Tuple[str, ...]): Canonical categories permitted by a mode.

	Returns:
	    bool: True when the category belongs to the mode policy.
	"""
	candidate = normalize_prompt_category( category )
	if not candidate:
		return False
	
	aliases: Dict[ str, Tuple[ str, ... ] ] = {
		'text': ('text', 'writing', 'written', 'document', 'question answering', 'summarization',
			'summary', 'rewrite', 'content generation'),
		'text generation': ('text generation', 'generate text', 'writing', 'copywriting',
			'creative writing', 'document generation'),
		'images': ('image', 'images', 'visual', 'vision', 'photo', 'photograph', 'picture',
			'graphic', 'graphics', 'illustration'),
		'image generation': ('image generation', 'generate image', 'text to image',
			'visual generation', 'picture generation', 'illustration generation'),
		'image analysis': ('image analysis', 'analyze image', 'visual analysis', 'vision analysis',
			'image understanding', 'visual understanding', 'computer vision', 'object detection',
			'image classification', 'ocr'),
		'image editing': ('image editing', 'edit image', 'photo editing', 'visual editing',
			'image modification', 'image transformation', 'retouch', 'inpainting'),
		'audio': ('audio', 'sound', 'speech', 'voice', 'spoken', 'listening'),
		'audio generation': ('audio generation', 'speech generation', 'voice generation',
			'sound generation', 'generate audio'),
		'transcription': ('transcription', 'transcribe', 'speech to text', 'audio to text',
			'speech recognition'),
		'translation': ('translation', 'translate', 'speech translation', 'audio translation'),
		'text to speech': ('text to speech', 'tts', 'speech synthesis', 'voice synthesis',
			'synthesize speech'), }
	
	for allowed_category in allowed_categories:
		canonical = normalize_prompt_category( allowed_category )
		for term in (canonical,) + aliases.get( canonical, ( ) ):
			normalized_term = normalize_prompt_category( term )
			if normalized_term and (candidate == normalized_term or normalized_term in candidate):
				return True
	
	return False

def render_system_prompt_expander( state_prefix: str, instruction_key: str,
	allowed_categories: Tuple[ str, ... ], label: str = 'System Instructions',
	height: int = 135 ) -> None:
	"""Render a category-driven system-instruction expander.

	Args:
	    state_prefix (str): Prefix used for mode-specific widget keys.
	    instruction_key (str): Session-state key containing editable instructions.
	    allowed_categories (Tuple[str, ...]): Canonical categories permitted by the mode.
	    label (str): Expander label.
	    height (int): Instruction text-area height.

	Returns:
	    None: This function renders Streamlit controls.
	"""
	try:
		category_key = f'{state_prefix}_prompt_category'
		prompt_id_key = f'{state_prefix}_prompt_id'
		st.session_state.setdefault( instruction_key, '' )
		st.session_state.setdefault( category_key, None )
		st.session_state.setdefault( prompt_id_key, None )
		
		database_categories = fetch_prompt_categories( cfg.DB_PATH )
		categories = [ category for category in database_categories if
			prompt_category_matches_policy( category, allowed_categories ) ]
		
		if st.session_state.get( category_key ) not in categories:
			st.session_state[ category_key ] = None
			st.session_state[ prompt_id_key ] = None
		
		def on_category_change( ) -> None:
			st.session_state[ prompt_id_key ] = None
			st.session_state[ instruction_key ] = ''
		
		def on_prompt_change( ) -> None:
			load_prompt_into_state( prompt_id_key, instruction_key )
		
		def on_clear( ) -> None:
			clear_prompt_state( category_key, prompt_id_key, instruction_key )
		
		def on_convert( ) -> None:
			convert_prompt_state( instruction_key )
		
		with st.expander( label=label, icon='🖥️', expanded=False, width='stretch' ):
			instruction_column, selector_column = st.columns( [ 0.70, 0.30 ] )
			with selector_column:
				placeholder = 'Select Category'
				if not database_categories:
					placeholder = 'No Categories in Prompts'
				elif not categories:
					placeholder = 'No Categories Match This Mode'
				
				st.selectbox( label='Category', options=categories, index=None, key=category_key,
					on_change=on_category_change, placeholder=placeholder, disabled=not categories,
					help='Categories are read from Prompts.Category and filtered for this mode.' )
				
				active_category = st.session_state.get( category_key )
				records = fetch_prompts_by_category( cfg.DB_PATH, str( active_category or '' ) )
				lookup = { int( record[ 'ID' ] ): record for record in records }
				prompt_ids = list( lookup.keys( ) )
				
				if st.session_state.get( prompt_id_key ) not in prompt_ids:
					st.session_state[ prompt_id_key ] = None
				
				st.selectbox( label='Prompt', options=prompt_ids,
					format_func=lambda prompt_id: format_prompt_option( prompt_id, lookup ),
					index=None, key=prompt_id_key, on_change=on_prompt_change, placeholder=(
						'Select Prompt' if active_category and prompt_ids else (
							'No Prompts Found' if active_category else 'Select Category First')),
					disabled=(not active_category or not prompt_ids) )
			
			with instruction_column:
				st.text_area( label='Enter Text', height=height, width='stretch',
					help=cfg.SYSTEM_INSTRUCTIONS, key=instruction_key )
			
			button_column, convert_column = st.columns( [ 0.80, 0.20 ] )
			with button_column:
				st.button( label='Clear Instructions', key=f'{state_prefix}_clear_instructions',
					icon='🧹', width='stretch', on_click=on_clear )
			with convert_column:
				st.button( label='XML ↔️ Markdown', key=f'{state_prefix}_convert_instructions',
					width='stretch', on_click=on_convert )
	
	except Exception as e:
		exception = Error( e )
		exception.module = 'app'
		exception.cause = 'render_system_prompt_expander'
		exception.method = ('render_system_prompt_expander( state_prefix: str, '
		                    'instruction_key: str, allowed_categories: Tuple[ str, ... ], '
		                    'label: str = "System Instructions", height: int = 135 ) -> None')
		Logger( ).write( exception )
		raise exception

def build_prompt( user_input: str ) -> str:
	"""Build prompt.
    
    Purpose:
        Builds prompt for the active workflow. The function assembles validated inputs,
        session-state values, and derived context into the structure expected by the next
        processing stage.
    
    Args:
        user_input (str): User input value used by this workflow.
    
    Returns:
        Value produced by the operation for display or downstream processing.
    """
	system_instructions = st.session_state.get( 'system_instructions', '' )
	use_semantic = bool( st.session_state.get( 'use_semantic', False ) )
	basic_docs = st.session_state.get( 'basic_docs', [ ] )
	messages = st.session_state.get( 'messages', [ ] )
	
	top_k_value = int( st.session_state.get( 'top_k', 0 ) )
	if top_k_value <= 0:
		top_k_value = 4
	
	prompt = f"<|system|>\n{system_instructions}\n</s>\n"
	
	if use_semantic:
		with sqlite3.connect( cfg.DB_PATH ) as conn:
			rows = conn.execute( "SELECT chunk, vector FROM embeddings" ).fetchall( )
		
		if rows:
			q = embedder.encode( [ user_input ] )[ 0 ]
			scored = [ (c, cosine_sim( q, np.frombuffer( v ) )) for c, v in rows ]
			for c, _ in sorted( scored, key=lambda x: x[ 1 ], reverse=True )[ :top_k_value ]:
				prompt += f"<|system|>\n{c}\n</s>\n"
	
	for d in basic_docs[ :6 ]:
		prompt += f"<|system|>\n{d}\n</s>\n"
	
	if isinstance( messages, list ):
		for msg in messages:
			role = ''
			content = ''
			
			if isinstance( msg, tuple ) or isinstance( msg, list ):
				if len( msg ) == 2:
					role = str( msg[ 0 ] or '' ).strip( )
					content = str( msg[ 1 ] or '' )
			elif isinstance( msg, dict ):
				role = str( msg.get( 'role', '' ) or '' ).strip( )
				content = str( msg.get( 'content', '' ) or '' )
			
			if role:
				prompt += f"<|{role}|>\n{content}\n</s>\n"
	
	prompt += f"<|user|>\n{user_input}\n</s>\n<|assistant|>\n"
	return prompt

# -------------- LLM  UTILITIES -------------------

@st.cache_resource
def load_embedder( ) -> SentenceTransformer:
	"""Load embedder.
    
    Purpose:
        Retrieves load embedder data for the current workflow. The function isolates lookup
        logic and returns normalized values that can be displayed, processed, or passed into
        other helpers.
    
    Returns:
        Value produced by the operation for display or downstream processing.
    """
	return SentenceTransformer( 'all-MiniLM-L6-v2' )

# ==============================================================================
# Init
# ==============================================================================

initialize_database( )
embedder = load_embedder( )
if not isinstance( st.session_state.get( 'messages' ), list ):
	st.session_state[ 'messages' ] = [ ]

if len( st.session_state[ 'messages' ] ) == 0:
	st.session_state[ 'messages' ] = load_history( )

if 'system_instructions' not in st.session_state:
	st.session_state[ 'system_instructions' ] = ''

# ======================================================================================
# Page Configuration
# ======================================================================================

st.set_page_config( page_title="Jeni", page_icon=cfg.FAVICON, layout="wide",
	initial_sidebar_state='collapsed' )

# ----- Glass Theme ------
st.html("""
<style>
/*
    Shared background:
    Keep the same gradients on each page shell layer so the header and app
    content show one continuous background. Adjust these colors and sizes
    to reuse the effect with another dark palette.
*/
html,
body,
#root {
    min-height: 100vh;
    background:
        radial-gradient(ellipse 34rem 28rem at 2rem 2rem,
                        rgba(0, 120, 252, 0.22), transparent 72%),
        radial-gradient(ellipse 28rem 24rem at 5rem 38rem,
                        rgba(80, 48, 150, 0.16), transparent 70%),
        #141414;
    background-attachment: fixed;
}

/* Let the shared background remain visible through Streamlit's app canvas. */
.stApp {
    background: transparent;
}

/* Keep the header clear so it does not create a separate horizontal band. */
[data-testid="stHeader"] {
    background: transparent;
}

/* Clear the sidebar's outer layer; the inner layer below provides the glass. */
[data-testid="stSidebar"] {
    background: transparent;
}

/*
    Frosted sidebar surface:
    Adjust the gradient colors, opacity, blur, and border to tune the glass
    appearance while keeping sidebar controls legible.
*/
[data-testid="stSidebar"] > div:first-child {
    background: linear-gradient(
        145deg,
        rgba(38, 44, 58, 0.68),
        rgba(17, 20, 28, 0.56)
    );
    backdrop-filter: blur(28px) saturate(175%);
    -webkit-backdrop-filter: blur(28px) saturate(175%);
    border-right: 1px solid rgba(210, 225, 255, 0.22);
    box-shadow:
        inset -1px 0 rgba(255, 255, 255, 0.08),
        inset 1px 0 rgba(255, 255, 255, 0.04);
}
</style>
""")

st.caption( cfg.APP_SUBTITLE )
inject_response_css( )
init_state( )

# ======================================================================================
# Sidebar
# ======================================================================================
with st.sidebar:
	style_subheaders( )
	st.logo( cfg.LOGO_PATH, size='large' )
	st.divider( )
	st.text( 'AI Mode' )
	mode = st.sidebar.radio( 'Select Mode', cfg.GEMINI_MODES, index=0,
		label_visibility='collapsed' )
	
	st.divider( )
	st.text( 'API Settings' )
	
	# -----API KEY Expander------------------------------
	with st.expander( label='Keys:', icon='🔑', expanded=False ):
		google_key = st.text_input( 'Google API Key', type='password',
			value=st.session_state.google_api_key or '',
			help='Overrides GOOGLE_API_KEY from config.py for this session only.' )
		
		if google_key:
			st.session_state.google_api_key = google_key
		
		gemini_key = st.text_input( 'Gemini API Key', type='password',
			value=st.session_state.gemini_api_key or '',
			help='Overrides GEMINI_API_KEY from config.py for this session only.' )
		
		if gemini_key:
			st.session_state.gemini_api_key = gemini_key
		
		googlemaps_key = st.text_input( 'Google Maps API Key', type='password',
			value=st.session_state.googlemaps_api_key or '',
			help='Overrides GOOGLEMAPS_API_KEY from config.py for this session only.' )
		
		if googlemaps_key:
			st.session_state.googlemaps_api_key = googlemaps_key
			os.environ[ 'GOOGLEMAPS_API_KEY' ] = googlemaps_key
		
		google_cse_id = st.text_input( 'Google Custom Search ID', type='password',
			value=st.session_state.google_cse_id or '',
			help='Overrides GOOGLE_CSE_ID from config.py for this session only.' )
		
		if google_cse_id:
			st.session_state.google_cse_id = google_cse_id
			os.environ[ 'GOOGLE_CSE_ID' ] = google_cse_id
		
		google_cloud_project_id = st.text_input( 'Google Cloud Project ID', type='password',
			value=st.session_state.google_cloud_project_id or '',
			help='Overrides GOOGLE_CLOUD_PROJECT_ID from config.py for this session only.' )
		
		if google_cloud_project_id:
			st.session_state.google_cloud_project_id = google_cloud_project_id
		
		google_cloud_location = st.text_input( 'Google Cloud Location', type='password',
			value=st.session_state.google_cloud_location or '',
			help='Overrides GOOGLE_CLOUD_LOCATION from config.py for this session only.' )
		
		if google_cloud_location:
			st.session_state.google_cloud_location = google_cloud_location
			os.environ[ 'GOOGLE_CLOUD_LOCATION' ] = google_cloud_location

apply_gemini_runtime_config( )

# ======================================================================================
# TEXT MODE
# ======================================================================================
if mode == 'Text':
	text_model = st.session_state.get( 'text_model', '' )
	text_number = st.session_state.get( 'text_number', 0 )
	text_max_urls = st.session_state.get( 'text_max_urls', 0 )
	text_max_tokens = st.session_state.get( 'text_max_tokens', 0 )
	text_top_percent = st.session_state.get( 'text_top_percent', 0.0 )
	text_top_k = st.session_state.get( 'text_top_k', 0 )
	text_frequency_penalty = st.session_state.get( 'text_frequency_penalty', 0.0 )
	text_presence_penalty = st.session_state.get( 'text_presence_penalty', 0.0 )
	text_temperature = st.session_state.get( 'text_temperature', 0.0 )
	text_stream = st.session_state.get( 'text_stream', False )
	text_background = st.session_state.get( 'text_background', False )
	text_reasoning = st.session_state.get( 'text_reasoning', '' )
	text_resolution = st.session_state.get( 'text_resolution', '' )
	text_media_resolution = st.session_state.get( 'text_media_resolution', '' )
	text_response_format = st.session_state.get( 'text_response_format', '' )
	text_response_schema = st.session_state.get( 'text_response_schema', '' )
	text_safety_profile = st.session_state.get( 'text_safety_profile', '' )
	text_tool_choice = st.session_state.get( 'text_tool_choice', '' )
	text_content = st.session_state.get( 'text_content', '' )
	text_tools = st.session_state.get( 'text_tools', [ ] )
	text_modalities = st.session_state.get( 'text_modalities', [ ] )
	text_context = st.session_state.get( 'text_context', [ ] )
	text_urls = st.session_state.get( 'text_urls', [ ] )
	text_stops = st.session_state.get( 'text_stops', [ ] )
	text_messages = st.session_state.get( 'text_messages', [ ] )
	text = Chat( )
	# ------------------------------------------------------------------
	# Main Chat UI
	# ------------------------------------------------------------------
	left, center, right = st.columns( [ 0.025, 0.95, 0.025 ] )
	with center:
		st.subheader( "💬 Text Generation", help=cfg.TEXT_GENERATION )
		st.divider( )
		if st.session_state.get( 'clear_instructions' ):
			st.session_state[ 'text_system_instructions' ] = ''
			st.session_state[ 'instructions_last_loaded' ] = ''
			st.session_state[ 'clear_instructions' ] = False
		# ------------------------------------------------------------------
		# Expander - Mind Controls
		# ------------------------------------------------------------------
		with st.expander( label='Mind Controls', icon='🧠', expanded=False, width='stretch' ):
			def reset_text_model_settings( ) -> None:
				for key in [ 'text_model', 'text_reasoning', 'text_modalities',
					'text_media_resolution', 'text_number', 'thinking_level' ]:
					if key in st.session_state:
						del st.session_state[ key ]
			
			def reset_text_inference_settings( ) -> None:
				for key in [ 'text_temperature', 'text_top_percent', 'text_top_k',
					'text_frequency_penalty', 'text_presence_penalty' ]:
					if key in st.session_state:
						del st.session_state[ key ]
			
			def reset_text_grounding_settings( ) -> None:
				for key in [ 'text_google_grounding', 'text_urls_input', 'text_max_urls',
					'text_tools', 'text_urls', 'selected_filestore_id', 'selected_filestore_label',
					'text_file_search_store_names', 'text_file_search_store_select' ]:
					if key in st.session_state:
						del st.session_state[ key ]
			
			def reset_text_response_settings( ) -> None:
				for key in [ 'text_max_tokens', 'text_response_format', 'text_response_schema',
					'text_stops', 'text_stops_input', 'text_safety_profile', 'text_stream' ]:
					if key in st.session_state:
						del st.session_state[ key ]
			
			# --------- LLM Settings
			with st.expander( label='LLM Settings', icon='🧊', expanded=False, width='stretch' ):
				model_c1, model_c2, model_c3, model_c4, model_c5 = st.columns(
					[ 0.20, 0.20, 0.20, 0.20, 0.20 ], border=True, gap='xxsmall' )
				# ---------- Model ------------
				with model_c1:
					text_model = st.selectbox( label='Model', options=list( text.model_options ),
						key='text_model', placeholder='Options', index=None,
						help='REQUIRED. Text Generation model used by the AI' )
				# ---------- Thinking Level ------------
				with model_c2:
					text.model = text_model or text.model
					text_reasoning = st.selectbox( label='Thinking Level',
						options=list( text.reasoning_options ), key='text_reasoning',
						help=cfg.REASONING, index=None, placeholder='Options' )
				# ---------- Response Modalities ------------
				with model_c3:
					text_modalities = st.multiselect( label='Response Modalities',
						options=list( text.modality_options ), key='text_modalities',
						help='Optional. Modality of the response', placeholder='Options' )
				# ---------- Media Resolution ------------
				with model_c4:
					text_media_resolution = st.selectbox( label='Resolution',
						options=list( text.media_options ), disabled=True,
						key='text_media_resolution',
						help='Optional. Requested media resolution for supported outputs.',
						index=None, placeholder='Options' )
				# ---------- Number/Candidates ------------
				with model_c5:
					text_number = st.slider( label='Candidates', min_value=0, max_value=50, step=1,
						help='Interactions returns one candidate.', disabled=True,
						key='text_number' )
				st.button( label='Reset', key='text_model_reset', width='stretch',
					on_click=reset_text_model_settings, icon='🔄' )
			
			# --------- Inference Settings
			with st.expander( label='Inference Settings', icon='🎚️', expanded=False,
					width='stretch' ):
				prm_c1, prm_c2, prm_c3, prm_c4, prm_c5 = st.columns(
					[ 0.20, 0.20, 0.20, 0.20, 0.20 ], border=True, gap='xxsmall' )
				# ---------- Temperature ------------
				with prm_c1:
					text_temperature = st.slider( disabled=True, label='Temperature',
						min_value=-2.0, max_value=2.0, step=0.01, help=cfg.TEMPERATURE,
						key='text_temperature' )
				# ---------- Top-P ------------
				with prm_c2:
					text_top_percent = st.slider( disabled=True, label='Top-P', min_value=0.0,
						max_value=1.0, step=0.01, help=cfg.TOP_P, key='text_top_percent' )
				# ---------- Top-K ------------
				with prm_c3:
					text_top_k = st.slider( label='Top K', min_value=0, max_value=20, step=1,
						help=cfg.TOP_K, disabled=True, key='text_top_k' )
				# ---------- Frequency ------------
				with prm_c4:
					text_frequency_penalty = st.slider( label='Frequency Penalty', min_value=-2.0,
						max_value=2.0, step=0.01, help=cfg.FREQUENCY_PENALTY, disabled=True,
						key='text_frequency_penalty' )
				# ---------- Presence ------------
				with prm_c5:
					text_presence_penalty = st.slider( label='Presence Penalty', min_value=-2.0,
						max_value=2.0, step=0.01, help=cfg.PRESENCE_PENALTY, disabled=True,
						key='text_presence_penalty' )
				st.button( label='Reset', key='text_inference_reset', width='stretch',
					on_click=reset_text_inference_settings, icon='🔄' )
			
			# --------- Grounding Settings
			with st.expander( label='Grounding / Context Settings', icon='🔎', expanded=False,
					width='stretch' ):
				ground_c1, ground_c2, ground_c3 = st.columns( [ 0.25, 0.25, 0.50 ], border=True,
					gap='xxsmall' )
				# ---------- Google Grounding ------------
				with ground_c1:
					text_google_grounding = st.toggle( label='Google Grounding',
						key='text_google_grounding',
						help='When enabled, Gemini grounds this Text response using Google '
						     'Search.' )
					if text_google_grounding:
						st.caption( 'Google Search grounding is enabled.' )
					else:
						st.caption( 'Google Search grounding is disabled.' )
				# ---------- Max URLs ------------
				with ground_c2:
					text_max_urls = st.slider( label='Max URLs', min_value=0, max_value=25, step=1,
						key='text_max_urls',
						help='Optional. Maximum number of URLs from the URL list to include.',
						width='stretch' )
				# ---------- URLs ------------
				with ground_c3:
					text_urls_input = st.text_input( label='URLs', key='text_urls_input',
						help='Optional. Enter URLs separated by semicolons for added prompt '
						     'context.', width='stretch',
						placeholder='https://example.com/page-1;https://example.com/page-2' )
				st.button( label='Reset', key='reset_text_grounding', width='stretch',
					on_click=reset_text_grounding_settings, icon='🔄' )
			
			# --------- Response Settings
			with st.expander( label='Output / Response Settings', icon='↔️', expanded=False,
					width='stretch' ):
				resp_c1, resp_c2, resp_c3, resp_c4, resp_c5, resp_c6 = st.columns(
					[ 0.16, 0.16, 0.17, 0.17, 0.17, 0.17 ], border=True, gap='xxsmall' )
				# ---------- Max Tokens ------------
				with resp_c1:
					text_max_tokens = st.slider( label='Max Tokens', min_value=0, max_value=100000,
						step=500, help=cfg.MAX_OUTPUT_TOKENS, key='text_max_tokens' )
				# ---------- Response Format ------------
				with resp_c2:
					text_response_format = st.selectbox( label='Response Format',
						options=list( text.format_options ), key='text_response_format',
						help='Optional. Desired Gemini response MIME type.', index=None,
						placeholder='Options' )
				# ---------- Response Schema ------------
				with resp_c3:
					text_response_schema = st.text_input( label='Response Schema',
						key='text_response_schema',
						disabled=text_response_format != 'application/json',
						help='Optional. JSON schema used when Response Format is '
						     'application/json.', width='stretch',
						placeholder='{"type":"object","properties":{"answer":{"type":"string"}},'
						            '"required":["answer"]}' )
				# ---------- Stops ------------
				with resp_c4:
					text_stops_input = st.text_input( label='Stop Sequences',
						key='text_stops_input', help=cfg.STOP_SEQUENCE, width='stretch',
						placeholder='Enter Stop Strings separated by commas' )
				# ---------- Safety ------------
				with resp_c5:
					safety_options = [ 'OFF', 'BLOCK_NONE', 'BLOCK_ONLY_HIGH',
						'BLOCK_MEDIUM_AND_ABOVE', 'BLOCK_LOW_AND_ABOVE' ]
					text_safety_profile = st.selectbox( label='Safety', options=safety_options,
						key='text_safety_profile',
						help='Optional. Gemini safety profile for the request.', index=None,
						placeholder='Options' )
				# ---------- Stream ------------
				with resp_c6:
					text_stream = st.toggle( label='Stream', key='text_stream', help=cfg.STREAM )
				st.button( label='Reset', key='reset_text_response', icon='🔄', width='stretch',
					on_click=reset_text_response_settings )
		
		# ------------------------------------------------------------------
		# Expander - System Instructions
		# ------------------------------------------------------------------
		render_system_prompt_expander( state_prefix='text',
			instruction_key='text_system_instructions', allowed_categories=TEXT_PROMPT_CATEGORIES,
			label='System Instructions', height=135 )
		
		st.markdown( cfg.BLUE_DIVIDER, unsafe_allow_html=True )
		
		if st.session_state.get( 'text_messages' ) is not None:
			for msg in st.session_state.text_messages:
				self_avatar = cfg.JENI if msg.get( 'role' ) == 'assistant' else None
				with st.chat_message( msg.get( 'role', 'assistant' ), avatar=self_avatar ):
					st.markdown( msg.get( 'content', '' ) )
					if msg.get( 'sources' ):
						display_grounding_sources( msg[ 'sources' ] )
		
		prompt = st.chat_input( 'Jeni Generate …' )
		if prompt is not None and str( prompt ).strip( ):
			prompt = str( prompt ).strip( )
			st.session_state.text_messages.append( { 'role': 'user', 'content': prompt, } )
			with st.chat_message( 'assistant', avatar=cfg.JENI ):
				with st.spinner( 'Thinking…' ):
					response = None
					stream_buffer: List[ str ] = [ ]
					stream_placeholder = st.empty( )
					try:
						structured_context = st.session_state.get( 'text_gemini_history', [ ] )
						if structured_context is None or len( structured_context ) == 0:
							structured_context = st.session_state.get( 'text_messages', [ ] )[
								:-1 ]
						selected_text_model = st.session_state.get( 'text_model' )
						if not selected_text_model:
							selected_text_model = text.model
						grounding_enabled = bool(
							st.session_state.get( 'text_google_grounding', False ) )
						derived_text_tools = [ 'google_search' ] if grounding_enabled else [ ]
						raw_text_urls = str( st.session_state.get( 'text_urls_input', '' ) or '' )
						derived_text_urls = [ url.strip( ) for url in raw_text_urls.split( ';' ) if
							url.strip( ) ]
						raw_text_stops = str( st.session_state.get( 'text_stops_input', '' ) or
						                      '' )
						derived_text_stops = [ stop.strip( ) for stop in raw_text_stops.split(
							',' )
							if stop.strip( ) ]
						derived_text_modalities = [ str( modality ).strip( ) for modality in
							st.session_state.get( 'text_modalities', [ ] ) if
							str( modality ).strip( ) ]
						response = text.generate_text( prompt=prompt, model=selected_text_model,
							number=1, top_k=0, frequency=0, presence=0,
							max_tokens=st.session_state.get( 'text_max_tokens' ),
							stops=derived_text_stops,
							instruct=st.session_state.get( 'text_system_instructions' ),
							response_format=st.session_state.get( 'text_response_format' ),
							tools=derived_text_tools, tool_choice=None,
							reasoning=st.session_state.get( 'text_reasoning' ),
							modalities=derived_text_modalities, media_resolution='',
							context=structured_context,
							content=st.session_state.get( 'text_content' ), urls=derived_text_urls,
							max_urls=st.session_state.get( 'text_max_urls' ),
							response_schema=text_response_schema if text_response_format ==
							                                        'application/json' else '',
							safety_profile=st.session_state.get( 'text_safety_profile' ),
							file_search_store_names=[ ],
							stream=st.session_state.get( 'text_stream', False ),
							stream_handler=on_stream_chunk if st.session_state.get( 'text_stream',
								False ) else None )
					
					except Exception as exc:
						err = Error( exc )
						st.error( f'Generation Failed: {err.info}' )
						response = None
					if response is not None and str( response ).strip( ):
						response_text = str( response ).strip( )
						if st.session_state.get( 'text_stream', False ):
							stream_placeholder.markdown( response_text )
						else:
							st.markdown( response_text )
						grounding_sources = text.get_grounding_sources( )
						st.session_state.last_sources = grounding_sources
						if grounding_sources:
							display_grounding_sources( grounding_sources )
						st.session_state.text_messages.append(
							{ 'role': 'assistant', 'content': response_text,
								'sources': grounding_sources } )
						st.session_state[ 'text_gemini_history' ] = (
							text.get_structured_history( ))
						update_counters( text.response )
						st.session_state.last_answer = response_text
					
					else:
						st.error( 'Generation Failed!.' )
		
		# --------  Reset Button
		if st.button( label='Clear Messages', icon='🧹' ):
			st.session_state.text_messages = [ ]
			st.session_state.text_gemini_history = [ ]
			st.session_state.last_answer = ''
			st.session_state.last_sources = [ ]
			st.rerun( )

# ======================================================================================
# IMAGES MODE
# ======================================================================================
elif mode == 'Images':
	image_model = st.session_state.get( 'image_model', '' )
	image_number = st.session_state.get( 'image_number', 1 )
	image_max_tokens = st.session_state.get( 'image_max_tokens', 0 )
	image_top_percent = st.session_state.get( 'image_top_percent', 0.0 )
	image_temperature = st.session_state.get( 'image_temperature', 0.0 )
	image_mime_type = st.session_state.get( 'image_mime_type', '' )
	image_mode = st.session_state.get( 'image_mode', '' )
	image_size = st.session_state.get( 'image_size', '' )
	image_aspect_ratio = st.session_state.get( 'image_aspect_ratio', '' )
	image_tools = st.session_state.get( 'image_tools', [ ] )
	image_input = st.session_state.get( 'image_input', [ ] )
	image_modality = st.session_state.get( 'image_modality', '' )
	image_grounded = st.session_state.get( 'image_grounded', False )
	image_image_search = st.session_state.get( 'image_image_search', False )
	image_system_instructions = st.session_state.get( 'image_system_instructions', '' )
	generator = None
	analyzer = None
	editor = None
	available_tasks = [ ]
	model_options = [ ]
	image = Images( )
	
	def clear_image_messages( ) -> None:
		"""Clear Images Mode messages.
		
		Purpose:
			Removes the shared Images Mode message history used by the Generation, Analysis,
			and Editing tabs.
		
		Returns:
			None: This function updates Streamlit session state through side effects.
		"""
		try:
			st.session_state[ 'image_input' ] = [ ]
			for operation in ( 'generation', 'analysis', 'editing' ):
				st.session_state.pop( f'image_{operation}_pending', None )
		except Exception as e:
			exception = Error( e )
			exception.module = 'app'
			exception.cause = 'clear_image_messages'
			exception.method = 'clear_image_messages( ) -> None'
			Logger( ).write( exception )
			raise exception
	
	def sync_image_tools( ) -> None:
		"""Synchronize Images Mode grounding tools.
		
		Purpose:
			Builds the Images Mode tool-selection list from the Google Search and Google Image
			Search controls.
		
		Returns:
			None: This function updates Streamlit session state through side effects.
		"""
		try:
			tools: List[ str ] = [ ]
			if st.session_state.get( 'image_grounded', False ):
				tools.append( 'google_search' )
			
			if st.session_state.get( 'image_image_search', False ):
				tools.append( 'image_search' )
			
			st.session_state[ 'image_tools' ] = tools
		except Exception as e:
			exception = Error( e )
			exception.module = 'app'
			exception.cause = 'sync_image_tools'
			exception.method = 'sync_image_tools( ) -> None'
			Logger( ).write( exception )
			raise exception
	
	def append_image_message( role: str, content: str ) -> None:
		"""Append an Images Mode message.
		
		Purpose:
			Adds a user or assistant message to the shared Images Mode display history.
		
		Args:
			role (str): Message role.
			content (str): Message content.
		
		Returns:
			None: This function updates Streamlit session state through side effects.
		
		Raises:
			Error: Raised when validation or message-state mutation fails.
			ValueError: Raised when ``role`` or ``content`` is missing.
		"""
		try:
			throw_if( 'role', role )
			throw_if( 'content', content )
			message_role = role
			message_content = content
			
			if 'image_input' not in st.session_state or not isinstance(
					st.session_state[ 'image_input' ], list ):
				st.session_state[ 'image_input' ] = [ ]
			
			st.session_state[ 'image_input' ].append(
				{ 'role': message_role, 'content': message_content } )
		except Exception as e:
			exception = Error( e )
			exception.module = 'app'
			exception.cause = 'append_image_message'
			exception.method = ('append_image_message( role: str, content: str ) -> None')
			Logger( ).write( exception )
			raise exception
	
	def reset_image_model_settings( ) -> None:
		"""Reset Images Mode model settings.
		
		Purpose:
			Removes the workflow, model, and inference widget values so their initial values
			are restored during the subsequent application rerun.
		
		Returns:
			None: This function updates Streamlit session state through side effects.
		"""
		for key in [ 'image_mode', 'image_model', 'image_top_percent', 'image_temperature' ]:
			st.session_state.pop( key, None )
	
	def reset_image_response_settings( ) -> None:
		"""Reset Images Mode response settings.
		
		Purpose:
			Removes the output-token, candidate-count, modality, and MIME-type widget values
			so their initial values are restored during the subsequent application rerun.
		
		Returns:
			None: This function updates Streamlit session state through side effects.
		"""
		for key in [ 'image_max_tokens', 'image_number', 'image_modality', 'image_mime_type' ]:
			st.session_state.pop( key, None )
	
	def reset_image_visual_settings( ) -> None:
		"""Reset Images Mode visual settings.
		
		Purpose:
			Removes the image-size, aspect-ratio, and grounding widget values so their initial
			values are restored during the subsequent application rerun.
		
		Returns:
			None: This function updates Streamlit session state through side effects.
		"""
		for key in [ 'image_size', 'image_aspect_ratio', 'image_grounded', 'image_image_search',
			'image_tools' ]:
			st.session_state.pop( key, None )
	
	if st.session_state.get( 'clear_instructions' ):
		st.session_state[ 'image_system_instructions' ] = ''
		st.session_state[ 'clear_image_instructions' ] = False
		st.session_state[ 'clear_instructions' ] = False
	
	# ------------------------------------------------------------------
	# Main Chat UI
	# ------------------------------------------------------------------
	left, center, right = st.columns( [ 0.025, 0.95, 0.025 ] )
	with (center):
		st.subheader( '📷 Images API', help=cfg.IMAGES_API )
		st.divider( )
		
		# ------------------------------------------------------------------
		# Expander - Mind Controls
		# ------------------------------------------------------------------
		with st.expander( label='Mind Controls', icon='🧠', expanded=False, width='stretch' ):
			
			# ------- LLM Settings ------------
			with st.expander( label='LLM Settings', icon='🧊', expanded=False, width='stretch' ):
				llm_c1, llm_c2, llm_c3, llm_c4 = st.columns( [ 0.25, 0.25, 0.25, 0.25 ],
					border=True, gap='xxsmall' )
				with llm_c1:
					modes = [ 'Generation', 'Analysis', 'Editing' ]
					st.selectbox( label='Image Mode', options=modes, key='image_mode',
						help='Available Gemini image workflows.', index=None,
						placeholder='Options' )
					image_mode = st.session_state.get( 'image_mode', '' )
				with llm_c2:
					if image_mode == 'Generation':
						models = list( cfg.GEMINI_GENERATION )
					elif image_mode == 'Analysis':
						models = list( cfg.GEMINI_ANALYSIS )
					elif image_mode == 'Editing':
						models = list( cfg.GEMINI_EDITING )
					else:
						models = list( image.model_options )
					if st.session_state.get( 'image_model' ) not in models:
						st.session_state.pop( 'image_model', None )
					st.selectbox( label='Select Model', options=models,
						help='REQUIRED. Gemini model used by the selected image workflow.',
						key='image_model', placeholder='Options', index=None )
					image_model = st.session_state.get( 'image_model', '' )
				with llm_c3:
					st.slider( disabled=True, label='Top-P', key='image_top_percent',
						value=float( st.session_state.get( 'image_top_percent', 0.0 ) ),
						min_value=0.0, max_value=1.0, step=0.01, help=cfg.TOP_P )
					image_top_percent = st.session_state.get( 'image_top_percent', 0.0 )
				with llm_c4:
					st.slider( disabled=True, label='Temperature', key='image_temperature',
						value=float( st.session_state.get( 'image_temperature', 0.0 ) ),
						min_value=0.0, max_value=1.0, step=0.01, help=cfg.TEMPERATURE )
					image_temperature = st.session_state.get( 'image_temperature', 0.0 )
				if st.button( label='Reset', key='image_model_reset', width='stretch', icon='🔄' ):
					reset_image_model_settings( )
					st.rerun( )
			
			# ------- Response Settings ------------
			with st.expander( label='Response Settings', icon='↔️', expanded=False,
					width='stretch' ):
				resp_c1, resp_c2, resp_c3, resp_c4 = st.columns( [ 0.25, 0.25, 0.25, 0.25 ],
					border=True, gap='xxsmall' )
				with resp_c1:
					st.slider( label='Max Output Tokens', min_value=0, max_value=100000,
						value=int( st.session_state.get( 'image_max_tokens', 0 ) ), step=1000,
						help=cfg.MAX_OUTPUT_TOKENS, key='image_max_tokens' )
					image_max_tokens = st.session_state.get( 'image_max_tokens', 0 )
				with resp_c2:
					st.slider( label='Candidates', min_value=1, max_value=8,
						value=int( st.session_state.get( 'image_number', 1 ) ), step=1,
						help='Interactions returns one candidate.', disabled=True,
						key='image_number' )
					image_number = st.session_state.get( 'image_number', 1 )
				with resp_c3:
					if image_mode == 'Analysis':
						modality_options = [ 'TEXT' ]
						if st.session_state.get( 'image_modality', '' ) != 'TEXT':
							st.session_state[ 'image_modality' ] = 'TEXT'
					else:
						modality_options = [ 'IMAGE', 'TEXT_AND_IMAGE' ]
					if st.session_state.get( 'image_modality' ) not in modality_options:
						st.session_state[ 'image_modality' ] = 'IMAGE'
					st.selectbox( label='Response Mode', options=modality_options,
						key='image_modality',
						help='Gemini response modalities used by the Image wrapper.', index=None,
						placeholder='Select Modality' )
					image_modality = st.session_state.get( 'image_modality', '' )
				with resp_c4:
					mime_enabled = image_mode in [ 'Generation', 'Editing' ]
					if mime_enabled:
						st.selectbox( label='Output MIME Type', options=image.mime_options,
							key='image_mime_type',
							help='Optional. Output image MIME type when the model '
							     'returns an image.', index=None, placeholder='Options' )
					else:
						st.text_input( label='Output MIME Type', value='Not used for Analysis',
							disabled=True )
						st.session_state[ 'image_mime_type' ] = ''
					image_mime_type = st.session_state.get( 'image_mime_type', '' )
				if st.button( label='Reset', key='image_response_reset', width='stretch',
						icon='🔄' ):
					reset_image_response_settings( )
					st.rerun( )
			
			# ------- Visual Settings ------------
			with st.expander( label='Visual Settings', icon='👁️', expanded=False,
					width='stretch' ):
				img_c1, img_c2, img_c3, img_c4 = st.columns( [ 0.25, 0.25, 0.25, 0.25 ],
					border=True, gap='xxsmall' )
				selected_image_model = str( image_model or image.model ).strip( )
				image.model = selected_image_model
				supports_image_size = image.supports_image_size( selected_image_model )
				supports_grounding = image.supports_search_grounding( selected_image_model )
				supports_image_search = image.supports_image_search( selected_image_model )
				visual_enabled = image_mode in [ 'Generation', 'Editing' ]
				if (not supports_grounding and st.session_state.get( 'image_grounded', False )):
					st.session_state[ 'image_grounded' ] = False
				if (not supports_image_search or not st.session_state.get( 'image_grounded',
						False )) and st.session_state.get( 'image_image_search', False ):
					st.session_state[ 'image_image_search' ] = False
				
				with img_c1:
					if visual_enabled:
						if st.session_state.get( 'image_aspect_ratio' ) not in image.aspect_options:
							st.session_state.pop( 'image_aspect_ratio', None )
						
						st.selectbox( label='Aspect Ratio', options=list( image.aspect_options ),
							help='Optional. Output aspect ratio for Gemini image '
							     'generation', key='image_aspect_ratio', placeholder='Options',
							index=None )
					else:
						st.text_input( label='Aspect Ratio', value='Not used for Analysis',
							disabled=True )
						st.session_state[ 'image_aspect_ratio' ] = ''
					image_aspect_ratio = st.session_state.get( 'image_aspect_ratio', '' )
				
				with img_c2:
					if visual_enabled and supports_image_size:
						st.selectbox( label='Image Size', options=list( image.size_options ),
							help='Optional. Output image size supported by the '
							     'selected Gemini image model.', key='image_size',
							placeholder='Options', index=None )
					else:
						message = 'Not supported by selected model'
						if not visual_enabled:
							message = 'Not used for Analysis'
						st.text_input( label='Image Size', value=message, disabled=True )
						st.session_state[ 'image_size' ] = ''
					image_size = st.session_state.get( 'image_size', '' )
				with img_c3:
					st.checkbox( label='Ground with Google Search', key='image_grounded',
						help='Enables Gemini Search grounding when supported by '
						     'the selected model.', disabled=not supports_grounding )
					if not supports_grounding:
						st.caption( 'Not supported by selected model.' )
					image_grounded = st.session_state.get( 'image_grounded', False )
				with img_c4:
					st.checkbox( label='Include Google Image Search', key='image_image_search',
						help='Available only when Google Image Search is supported '
						     'and grounding is enabled.', disabled=(
								not supports_image_search or not st.session_state.get(
							'image_grounded', False )) )
					image_image_search = st.session_state.get( 'image_image_search', False )
				sync_image_tools( )
				if st.button( label='Reset', key='image_visual_reset', width='stretch',
						icon='🔄' ):
					reset_image_visual_settings( )
					st.rerun( )
		
		# ------------------------------------------------------------------
		# Expander - System Instructions
		# ------------------------------------------------------------------
		render_system_prompt_expander( state_prefix='image',
			instruction_key='image_system_instructions',
			allowed_categories=IMAGE_PROMPT_CATEGORIES,
			label='System Instructions', height=135 )
		
		# ------------------------------------------------------------------
		# Image Workflows
		# ------------------------------------------------------------------
		tab_gen, tab_analyze, tab_edit = st.tabs( [ 'Generate', 'Analyze', 'Edit' ] )
		
		# ------- Image Generation ------------
		with tab_gen:
			if st.session_state.get( 'image_input' ) is not None:
				for msg in st.session_state.get( 'image_input', [ ] ):
					with st.chat_message( msg.get( 'role', 'assistant' ), avatar=None ):
						st.markdown( msg.get( 'content', '' ) )
			
			generation_prompt = st.chat_input( 'Enter image generation prompt...',
				key='image_generation_prompt', disabled=image_mode != 'Generation' )
			if generation_prompt:
				st.session_state[ 'image_generation_pending' ] = generation_prompt
			generation_prompt = st.session_state.get( 'image_generation_pending', '' )
			gen_c1, gen_c2, gen_c3 = st.columns( [ 0.2, 0.2, 0.8 ] )
			with gen_c1:
				if st.button( 'Generate Image', disabled=image_mode != 'Generation', icon='🎨' ):
					with st.spinner( 'Generating…' ):
						try:
							if (not generation_prompt or not str( generation_prompt ).strip( )):
								st.warning( 'Enter a prompt before generating an image.' )
							
							elif not image_model:
								st.warning( 'Select a model before generating an image.' )
							
							else:
								generation_prompt = str( generation_prompt ).strip( )
								append_image_message( 'user', generation_prompt )
								result = image.generate( prompt=generation_prompt,
									model=image_model, aspect=image_aspect_ratio, number=1,
									max_tokens=image_max_tokens, resolution=image_size,
									instruct=st.session_state.get( 'image_system_instructions',
										'' ), output_mime_type=image_mime_type,
									response_modalities=image_modality, grounded=image_grounded,
									image_search=image_image_search )
								if result is not None:
									st.session_state.pop( 'image_generation_pending', None )
									st.image( result, use_container_width=True )
									append_image_message( 'assistant',
										'Generated image returned successfully.' )
								else:
									st.warning( 'No image was returned by the model.' )
								update_counters( image.response )
						
						except Exception as e:
							exception = Error( e )
							exception.module = 'app'
							exception.cause = 'Images Mode'
							exception.method = ('Image Generation workflow')
							Logger( ).write( exception )
							st.error( f'Image generation failed: {exception.info}' )
			with gen_c2:
				if st.button( label='Clear Messages', key='clear_image_generation', icon='🧹' ):
					clear_image_messages( )
					st.rerun( )
		
		# ------- Image Analysis ------------
		with tab_analyze:
			uploaded_analysis_image = st.file_uploader( 'Upload an image for analysis',
				type=[ 'png', 'jpg', 'jpeg', 'webp' ], accept_multiple_files=False,
				key='images_analyze_uploader' )
			analysis_path = None
			if uploaded_analysis_image:
				st.image( uploaded_analysis_image, caption='Uploaded image preview', width=250 )
			if st.session_state.get( 'image_input' ) is not None:
				for msg in st.session_state.get( 'image_input', [ ] ):
					with st.chat_message( msg.get( 'role', 'assistant' ), avatar=None ):
						st.markdown( msg.get( 'content', '' ) )
			st.markdown( cfg.BLUE_DIVIDER, unsafe_allow_html=True )
			analysis_prompt = st.chat_input( 'Enter image analysis prompt …',
				key='image_analysis_prompt', disabled=image_mode != 'Analysis' )
			if analysis_prompt:
				st.session_state[ 'image_analysis_pending' ] = analysis_prompt
			analysis_prompt = st.session_state.get( 'image_analysis_pending', '' )
			ana_c1, ana_c2 = st.columns( [ 0.2, 0.8 ] )
			with ana_c1:
				if st.button( 'Analyze Image', disabled=image_mode != 'Analysis', icon='🔬' ):
					with st.spinner( 'Analyzing image…' ):
						try:
							if uploaded_analysis_image is None:
								st.warning( 'Upload an image before analyzing.' )
							
							elif (not analysis_prompt or not str( analysis_prompt ).strip( )):
								st.warning( 'Enter an analysis prompt before analyzing '
								            'the image.' )
							
							elif not image_model:
								st.warning( 'Select a model before analyzing an image.' )
							
							else:
								analysis_prompt = str( analysis_prompt ).strip( )
								append_image_message( 'user', analysis_prompt )
								analysis_path = save_temp( uploaded_analysis_image )
								if not analysis_path:
									raise ValueError( 'Unable to prepare image.' )
								analysis_result = image.analyze( prompt=analysis_prompt,
									path=analysis_path, model=image_model, number=1,
									max_tokens=image_max_tokens,
									instruct=st.session_state.get( 'image_system_instructions',
										'' ), response_modalities='TEXT', grounded=image_grounded,
									image_search=image_image_search )
								if analysis_result is None:
									st.warning( 'No analysis output returned by the model.' )
								else:
									st.session_state.pop( 'image_analysis_pending', None )
									st.markdown( '**Analysis result:**' )
									st.write( analysis_result )
									append_image_message( 'assistant', str( analysis_result ) )
								update_counters( image.response )
						
						except Exception as e:
							exception = Error( e )
							exception.module = 'app'
							exception.cause = 'Images Mode'
							exception.method = 'Image Analysis workflow'
							Logger( ).write( exception )
							st.error( f'Analysis failed: {exception.info}' )
						finally:
							if analysis_path:
								Path( analysis_path ).unlink( missing_ok=True )
			with ana_c2:
				if st.button( label='Clear Messages', key='clear_image_analysis', icon='🧹' ):
					clear_image_messages( )
					st.rerun( )
		
		# ------- Image Editing ------------
		with tab_edit:
			uploaded_edit_image = st.file_uploader( 'Upload Image for Edit',
				type=[ 'png', 'jpg', 'jpeg', 'webp' ], accept_multiple_files=False,
				key='images_edit_uploader' )
			edit_path = None
			if uploaded_edit_image:
				st.image( uploaded_edit_image, caption='Uploaded image preview', width=250 )
			if st.session_state.get( 'image_input' ) is not None:
				for msg in st.session_state.get( 'image_input', [ ] ):
					with st.chat_message( msg.get( 'role', 'assistant' ), avatar=None ):
						st.markdown( msg.get( 'content', '' ) )
			st.markdown( cfg.BLUE_DIVIDER, unsafe_allow_html=True )
			edit_prompt = st.chat_input( 'Enter image editing prompt …',
				key='image_editing_prompt',
				disabled=image_mode != 'Editing' )
			if edit_prompt:
				st.session_state[ 'image_editing_pending' ] = edit_prompt
			edit_prompt = st.session_state.get( 'image_editing_pending', '' )
			edit_c1, edit_c2 = st.columns( [ 0.2, 0.8 ] )
			with edit_c1:
				if st.button( 'Edit Image', disabled=image_mode != 'Editing', icon='✏️' ):
					with st.spinner( 'Editing image…' ):
						try:
							if uploaded_edit_image is None:
								st.warning( 'Upload an image before editing.' )
							
							elif (not edit_prompt or not str( edit_prompt ).strip( )):
								st.warning( 'Enter an editing prompt before editing '
								            'the image.' )
							
							elif not image_model:
								st.warning( 'Select a model before editing an image.' )
							
							else:
								edit_prompt = str( edit_prompt ).strip( )
								append_image_message( 'user', edit_prompt )
								edit_path = save_temp( uploaded_edit_image )
								if not edit_path:
									raise ValueError( 'Unable to prepare image.' )
								edit_result = image.edit( prompt=edit_prompt, path=edit_path,
									model=image_model, aspect=image_aspect_ratio, number=1,
									max_tokens=image_max_tokens, resolution=image_size,
									instruct=st.session_state.get( 'image_system_instructions',
										'' ), output_mime_type=image_mime_type,
									response_modalities=image_modality, grounded=image_grounded,
									image_search=image_image_search )
								if edit_result is not None:
									st.session_state.pop( 'image_editing_pending', None )
									st.image( edit_result, use_container_width=True )
									append_image_message( 'assistant',
										'Edited image returned successfully.' )
								else:
									st.warning( 'No edited image was returned by the model.' )
								update_counters( image.response )
						
						except Exception as e:
							exception = Error( e )
							exception.module = 'app'
							exception.cause = 'Images Mode'
							exception.method = 'Image Editing workflow'
							Logger( ).write( exception )
							st.error( f'Image editing failed: {exception.info}' )
						finally:
							if edit_path:
								Path( edit_path ).unlink( missing_ok=True )
			with edit_c2:
				if st.button( label='Clear Messages', key='clear_image_editing', icon='🧹' ):
					clear_image_messages( )
					st.rerun( )

# ======================================================================================
# AUDIO MODE
# ======================================================================================
elif mode == 'Audio':
	audio_model = st.session_state.get( 'audio_model', '' )
	audio_top_percent = st.session_state.get( 'audio_top_percent', 0.0 )
	audio_freq = st.session_state.get( 'audio_frequency_penalty', 0.0 )
	audio_presence = st.session_state.get( 'audio_presence_penalty', 0.0 )
	audio_number = st.session_state.get( 'audio_number', 0 )
	audio_temperature = st.session_state.get( 'audio_temperature', 0.0 )
	audio_start = st.session_state.get( 'audio_start_time', 0.0 )
	audio_end = st.session_state.get( 'audio_end_time', 0.0 )
	audio_stream = st.session_state.get( 'audio_stream', False )
	audio_store = st.session_state.get( 'audio_store', False )
	audio_background = st.session_state.get( 'audio_background', True )
	audio_loop = st.session_state.get( 'audio_loop', False )
	audio_autoplay = st.session_state.get( 'audio_autoplay', False )
	audio_input = st.session_state.get( 'audio_input', '' )
	audio_task = st.session_state.get( 'audio_task', '' )
	audio_language = st.session_state.get( 'audio_language', '' )
	audio_format = st.session_state.get( 'audio_format', '' )
	audio_file = st.session_state.get( 'audio_file', '' )
	audio_media_resolution = st.session_state.get( 'audio_media_resolution', '' )
	audio_reasoning = st.session_state.get( 'audio_reasoning', '' )
	audio_choice = st.session_state.get( 'audio_tool_choice', '' )
	audio_voice = st.session_state.get( 'audio_voice', '' )
	audio_messages = st.session_state.get( 'audio_messages', [ ] )
	audio_rate = st.session_state.get( 'audio_rate', '' )
	audio_system_instructions = st.session_state.get( 'audio_system_instructions', '' )
	transcriber = Transcription( )
	translator = Translation( )
	tts = TTS( )
	
	available_tasks = [ 'Transcribe', 'Translate', 'Text-to-Speech' ]
	model_options: List[ str ] = [ ]
	
	# -------- Audio Mode State Guards --------
	if not isinstance( st.session_state.get( 'audio_messages' ), list ):
		st.session_state[ 'audio_messages' ] = [ ]
	
	if not isinstance( st.session_state.get( 'audio_context' ), list ):
		st.session_state[ 'audio_context' ] = [ ]
	
	if 'audio_chat_instruction' not in st.session_state:
		st.session_state[ 'audio_chat_instruction' ] = ''
	
	# --------- Audio Mode Helpers -------------
	def append_audio_message( role: str, content: str ) -> None:
		"""Append an Audio Mode message.
		
		Purpose:
		    Adds a normalized user or assistant message to the Audio Mode conversation
		    history. Empty roles and message content are ignored.
		
		Args:
		    role (str): Message role, such as user or assistant.
		    content (str): Textual content to add to the conversation.
		
		Returns:
		    None: This function updates Streamlit session state through side effects.
		"""
		try:
			message_role = str( role or '' ).strip( )
			message_content = str( content or '' ).strip( )
			if not message_role or not message_content:
				return
			
			if not isinstance( st.session_state.get( 'audio_messages' ), list ):
				st.session_state[ 'audio_messages' ] = [ ]
			
			st.session_state[ 'audio_messages' ].append(
				{ 'role': message_role, 'content': message_content, } )
		except Exception as e:
			exception = Error( e )
			exception.module = 'app'
			exception.cause = 'append_audio_message'
			exception.method = 'append_audio_message( role: str, content: str ) -> None'
			Logger( ).write( exception )
			raise exception
	
	def clear_audio_messages( ) -> None:
		"""Clear Audio Mode conversation history.
		
		Purpose:
		    Removes Audio Mode chat messages and pending chat instructions without changing
		    model settings, uploaded files, recordings, or generated output.
		
		Returns:
		    None: This function updates Streamlit session state through side effects.
		"""
		try:
			st.session_state[ 'audio_messages' ] = [ ]
			st.session_state[ 'audio_context' ] = [ ]
			st.session_state[ 'audio_input' ] = ''
			st.session_state[ 'audio_chat_instruction' ] = ''
		except Exception as e:
			exception = Error( e )
			exception.module = 'app'
			exception.cause = 'clear_audio_messages'
			exception.method = 'clear_audio_messages( ) -> None'
			Logger( ).write( exception )
			raise exception
	
	def clear_audio_output( ) -> None:
		"""Clear Audio Mode output.
		
		Purpose:
		    Removes generated audio bytes and textual transcription or translation output
		    while preserving conversation history and configuration controls.
		
		Returns:
		    None: This function updates Streamlit session state through side effects.
		"""
		try:
			st.session_state[ 'audio_output' ] = ''
			st.session_state[ 'audio_output_bytes' ] = None
			st.session_state[ 'audio_file' ] = ''
		except Exception as e:
			exception = Error( e )
			exception.module = 'app'
			exception.cause = 'clear_audio_output'
			exception.method = 'clear_audio_output( ) -> None'
			Logger( ).write( exception )
			raise exception
	
	def reset_audio_model_settings( ) -> None:
		"""Reset Audio Mode model settings.
		
		Purpose:
		    Removes widget-backed model settings before Streamlit instantiates the controls
		    during the subsequent application rerun.
		
		Returns:
		    None: This function updates Streamlit session state through side effects.
		"""
		for key in [ 'audio_task', 'audio_model', 'audio_language', 'audio_voice', 'audio_rate',
			'audio_format' ]:
			st.session_state.pop( key, None )
	
	def reset_audio_inference_settings( ) -> None:
		"""Reset Audio Mode inference settings.
		
		Purpose:
		    Removes the Audio Mode sampling and penalty controls so their initial values are
		    restored during the subsequent application rerun.
		
		Returns:
		    None: This function updates Streamlit session state through side effects.
		"""
		for key in [ 'audio_top_percent', 'audio_temperature', 'audio_presence_penalty',
			'audio_frequency_penalty' ]:
			st.session_state.pop( key, None )
	
	def reset_audio_response_settings( ) -> None:
		"""Reset Audio Mode response settings.
		
		Purpose:
		    Removes playback, trimming, and output-token controls so their initial values are
		    restored during the subsequent application rerun.
		
		Returns:
		    None: This function updates Streamlit session state through side effects.
		"""
		for key in [ 'audio_autoplay', 'audio_loop', 'audio_start_time', 'audio_end_time',
			'audio_max_tokens' ]:
			st.session_state.pop( key, None )
	
	def build_audio_instructions( ) -> str:
		"""Build the active Audio Mode instruction string.
		
		Purpose:
		    Combines the selected Audio Mode system prompt with the optional instruction
		    submitted through the chat input.
		
		Returns:
		    str: Combined instruction text for the selected audio provider wrapper.
		"""
		system_text = str( st.session_state.get( 'audio_system_instructions', '' ) or '' ).strip( )
		
		chat_text = str( st.session_state.get( 'audio_chat_instruction', '' ) or '' ).strip( )
		
		instruction_parts = [ part for part in [ system_text, chat_text ] if part ]
		
		return '\n\n'.join( instruction_parts ).strip( )
	
	def run_audio_task( source_path: str ) -> Optional[ str ]:
		"""Run the selected file-based Audio Mode task.
		
		Purpose:
		    Executes transcription or translation against an uploaded or recorded audio file
		    using the active Audio Mode configuration and instruction context.
		
		Args:
		    source_path (str): Local temporary path containing the audio input.
		
		Returns:
		    Optional[str]: Transcript or translation returned by the active provider wrapper.
		"""
		try:
			throw_if( 'source_path', source_path )
			
			selected_task = str( st.session_state.get( 'audio_task', '' ) or '' ).strip( )
			
			selected_model = str( st.session_state.get( 'audio_model', '' ) or '' ).strip( )
			
			if not selected_task:
				raise ValueError( 'Select an Audio Mode before running an audio task.' )
			
			if not selected_model:
				raise ValueError( 'Select an audio model before running an audio task.' )
			
			instructions = build_audio_instructions( )
			
			if selected_task == 'Transcribe':
				return transcriber.transcribe( source_path, model=selected_model,
					language=st.session_state.get( 'audio_language' ),
					temperature=st.session_state.get( 'audio_temperature' ),
					top_p=st.session_state.get( 'audio_top_percent' ),
					frequency=0,
					presence=0,
					max_tokens=st.session_state.get( 'audio_max_tokens' ),
					start_time=st.session_state.get( 'audio_start_time' ),
					end_time=st.session_state.get( 'audio_end_time' ), instruct=instructions )
			
			if selected_task == 'Translate':
				return translator.translate( source_path,
					target_language=st.session_state.get( 'audio_language' ), model=selected_model,
					temperature=st.session_state.get( 'audio_temperature' ),
					top_p=st.session_state.get( 'audio_top_percent' ),
					frequency=0,
					presence=0,
					max_tokens=st.session_state.get( 'audio_max_tokens' ),
					start_time=st.session_state.get( 'audio_start_time' ),
					end_time=st.session_state.get( 'audio_end_time' ), instruct=instructions )
			
			return None
		except Exception as e:
			exception = Error( e )
			exception.module = 'app'
			exception.cause = 'run_audio_task'
			exception.method = 'run_audio_task( source_path: str ) -> Optional[ str ]'
			Logger( ).write( exception )
			raise exception
	
	def run_text_to_speech( prompt: str ) -> Optional[ bytes ]:
		"""Generate speech from submitted text.
		
		Purpose:
		    Executes the Text-to-Speech workflow using the active model, voice, response,
		    inference, and system-instruction settings.
		
		Args:
		    prompt (str): Text to synthesize into speech.
		
		Returns:
		    Optional[bytes]: Generated audio content returned by the TTS wrapper.
		"""
		try:
			prompt_text = str( prompt or '' ).strip( )
			if not prompt_text:
				raise ValueError( 'Enter text before generating speech.' )
			
			selected_model = str( st.session_state.get( 'audio_model', '' ) or '' ).strip( )
			
			if not selected_model:
				raise ValueError( 'Select a text-to-speech model before generating audio.' )
			
			selected_voice = str( st.session_state.get( 'audio_voice', '' ) or '' ).strip( )
			
			if not selected_voice:
				raise ValueError( 'Select a voice before generating audio.' )
			
			return tts.create_speech( prompt_text, model=selected_model,
				format=st.session_state.get( 'audio_format' ), voice=selected_voice,
				temperature=st.session_state.get( 'audio_temperature' ),
				top_p=st.session_state.get( 'audio_top_percent' ),
				frequency=0,
				presense=0,
				max_tokens=st.session_state.get( 'audio_max_tokens' ),
				instruct=build_audio_instructions( ) )
		except Exception as e:
			exception = Error( e )
			exception.module = 'app'
			exception.cause = 'run_text_to_speech'
			exception.method = 'run_text_to_speech( prompt: str ) -> Optional[ bytes ]'
			Logger( ).write( exception )
			raise exception
	
	# ----------- Instruction Clearing Contract ----------
	if st.session_state.get( 'clear_instructions' ):
		st.session_state[ 'audio_system_instructions' ] = ''
		st.session_state[ 'clear_audio_instructions' ] = False
		st.session_state[ 'clear_instructions' ] = False
	
	# ------------------------------------------------------------------
	# Main Chat UI
	# ------------------------------------------------------------------
	left, center, right = st.columns( [ 0.025, 0.95, 0.025 ] )
	with center:
		st.subheader( '🎧 Audio API', help=cfg.AUDIO_API )
		st.divider( )
		
		# ------------------------------------------------------------------
		# Expander - Mind Controls
		# ------------------------------------------------------------------
		with st.expander( label='Mind Controls', icon='🧠', expanded=False, width='stretch' ):
			
			# -------- LLM Settings ---------
			with st.expander( label='LLM Settings', icon='🧊', expanded=False, width='stretch' ):
				aud_c1, aud_c2, aud_c3, aud_c4, aud_c5 = st.columns( [ 0.2, 0.2, 0.2, 0.2, 0.2 ],
					gap='xxsmall', border=True )
				with aud_c1:
					if not available_tasks:
						st.info( 'Audio is not supported by the selected provider.' )
						audio_task = None
					else:
						audio_task = st.selectbox( label='Mode', options=available_tasks,
							key='audio_task', placeholder='Options', index=None )
				if audio_task != st.session_state.get( 'audio_previous_task' ):
					st.session_state[ 'audio_previous_task' ] = audio_task
					for key in ('audio_model', 'audio_format', 'audio_language', 'audio_voice',
						'audio_chat_instruction', 'audio_uploaded_file', 'audio_recording',
						'audio_input', 'audio_tts_prompt', 'audio_start_time', 'audio_end_time',
						'audio_output_display'):
						st.session_state.pop( key, None )
					clear_audio_output( )
				with aud_c2:
					if audio_task == 'Transcribe':
						model_options = list( transcriber.model_options )
					elif audio_task == 'Translate':
						model_options = list( translator.model_options )
					elif audio_task == 'Text-to-Speech':
						model_options = list( tts.model_options )
					else:
						model_options = list( tts.model_options )
					if model_options:
						audio_model = st.selectbox( label='Model', options=model_options,
							key='audio_model', placeholder='Options', index=None )
				with aud_c3:
					if audio_task in ('Transcribe', 'Translate'):
						audio_object = (transcriber if audio_task == 'Transcribe' else translator)
						if hasattr( audio_object, 'language_options' ):
							audio_language = st.selectbox( label='Language',
								options=list( audio_object.language_options ),
								key='audio_language',
								placeholder='Options', index=None )
					
					elif audio_task == 'Text-to-Speech':
						if hasattr( tts, 'voice_options' ):
							audio_voice = st.selectbox( label='Voice',
								options=list( tts.voice_options ), key='audio_voice',
								placeholder='Options', index=None )
					else:
						st.text_input( label='Language / Voice', value='Select an Audio Mode',
							disabled=True )
				with aud_c4:
					audio_rate = st.selectbox( label='Sample Rate', options=cfg.SAMPLE_RATES,
						key='audio_rate',
						help='Microphone capture rate. Synthesized WAV audio uses 24 kHz.',
						disabled=audio_task not in ('Transcribe', 'Translate'),
						placeholder='Options', index=None )
				with aud_c5:
					if audio_task == 'Text-to-Speech':
						if st.session_state.get( 'audio_format' ) not in tts.format_options:
							st.session_state[ 'audio_format' ] = tts.format_options[ 0 ]
						audio_format = st.selectbox( label='Format', options=tts.format_options,
							key='audio_format' )
					else:
						st.text_input( label='Format',
							value='Detected from source' if audio_task else 'Select an Audio Mode',
							disabled=True )
				st.button( label='Reset', key='audio_model_reset', width='stretch',
					on_click=reset_audio_model_settings )
			
			# -------- Inference Settings --------
			with st.expander( label='Inference Settings', icon='🎚️', expanded=False,
					width='stretch' ):
				prm_c1, prm_c2, prm_c3, prm_c4 = st.columns( [ 0.25, 0.25, 0.25, 0.25 ],
					border=True, gap='medium' )
				with prm_c1:
					audio_top_percent = st.slider( label='Top-P', key='audio_top_percent',
						min_value=0.0, max_value=1.0, step=0.01, help=cfg.TOP_P )
				with prm_c2:
					audio_freq = st.slider( label='Frequency Penalty', disabled=True,
						key='audio_frequency_penalty', min_value=-2.0, max_value=2.0, step=0.01,
						help=cfg.FREQUENCY_PENALTY )
				with prm_c3:
					audio_presence = st.slider( label='Presence Penalty', disabled=True,
						key='audio_presence_penalty', min_value=-2.0, max_value=2.0, step=0.01,
						help=cfg.PRESENCE_PENALTY )
				with prm_c4:
					audio_temperature = st.slider( label='Temperature', key='audio_temperature',
						min_value=0.0, max_value=1.0, step=0.01, help=cfg.TEMPERATURE )
				st.button( label='Reset', key='audio_inference_reset', width='stretch',
					on_click=reset_audio_inference_settings )
			
			# -------- Response Settings --------
			with st.expander( label='Response Settings', icon='↔️', expanded=False,
					width='stretch' ):
				resp_c1, resp_c2, resp_c3, resp_c4, resp_c5 = st.columns(
					[ 0.20, 0.20, 0.20, 0.20, 0.20 ], gap='xxsmall', border=True )
				with resp_c1:
					audio_loop = st.toggle( label='Loop Audio', key='audio_loop' )
				with resp_c2:
					audio_autoplay = st.toggle( label='Auto Play', key='audio_autoplay' )
				with resp_c3:
					audio_start = st.slider( label='Start Time:', min_value=0.00, max_value=300.00,
						help='Playback start and transcription or translation start, in seconds.',
						step=0.01, key='audio_start_time' )
				with resp_c4:
					audio_end = st.slider( label='End Time:', min_value=0.00, max_value=300.00,
						help='Playback and processing end in seconds. Zero uses the full '
						     'remainder.',
						step=0.01, key='audio_end_time' )
				if audio_end and audio_end <= audio_start:
					st.warning(
						'Choose an end time after the start time, or zero for the full '
						'remainder.' )
				if audio_end <= audio_start:
					audio_end = None
				with resp_c5:
					audio_max_tokens = st.slider( label='Max Output Tokens', min_value=0,
						max_value=100000, step=1000, help=cfg.MAX_OUTPUT_TOKENS,
						key='audio_max_tokens' )
				st.button( label='Reset', key='audio_response_reset', width='stretch',
					on_click=reset_audio_response_settings )
		
		# ------------------------------------------------------------------
		# Expander — Audio System Instructions
		# ------------------------------------------------------------------
		render_system_prompt_expander( state_prefix='audio',
			instruction_key='audio_system_instructions',
			allowed_categories=AUDIO_PROMPT_CATEGORIES,
			label='System Instructions', height=135 )
		
		# ------------------------------------------------------------------
		# Audio Workspace
		# ------------------------------------------------------------------
		left_audio, center_audio, right_audio = st.columns( [ 0.33, 0.33, 0.33 ], border=True,
			gap='medium' )
		with left_audio:
			if audio_task in ('Transcribe', 'Translate'):
				uploaded = st.file_uploader( label='Input File',
					type=[ 'wav', 'mp3', 'm4a', 'flac' ], key='audio_uploaded_file' )
				if uploaded is not None:
					st.audio( uploaded.getvalue( ), start_time=audio_start, end_time=audio_end,
						loop=audio_loop, autoplay=False )
					if st.button( label=f'Run {audio_task}', key='audio_uploaded_run',
							width='stretch' ):
						with st.spinner( f'{audio_task}ing…' ):
							tmp_path = None
							try:
								tmp_path = save_temp( uploaded )
								if not tmp_path:
									raise ValueError(
										'The uploaded audio file could not be prepared.' )
								result = run_audio_task( tmp_path )
								if result is None or not str( result ).strip( ):
									raise ValueError(
										f'The {audio_task.lower( )} model returned no output.' )
								result_text = str( result ).strip( )
								st.session_state[ 'audio_output' ] = result_text
								st.session_state[ 'audio_output_bytes' ] = None
								append_audio_message( role='user',
									content=(f'{audio_task} uploaded audio file: '
									         f'{uploaded.name}') )
								append_audio_message( role='assistant', content=result_text )
								st.text_area( label=audio_task, value=result_text, height=300,
									disabled=True, key=f'audio_uploaded_result_{audio_task}' )
								try:
									provider_response = (getattr( transcriber, 'response',
										None ) if audio_task == 'Transcribe' else getattr(
										translator, 'response', None ))
									update_counters( provider_response )
								except Exception:
									pass
							
							except Exception as e:
								st.error( f'{audio_task} failed: {e}' )
							finally:
								if tmp_path:
									Path( tmp_path ).unlink( missing_ok=True )
			elif audio_task == 'Text-to-Speech':
				tts_text = st.text_area( label='Enter Text to Synthesize',
					value=str( st.session_state.get( 'audio_input', '' ) or '' ),
					key='audio_tts_prompt', height=300 )
				if st.button( label='Generate Audio', key='audio_generate_speech',
						width='stretch' ):
					with st.spinner( 'Synthesizing speech…' ):
						try:
							audio_bytes = run_text_to_speech( tts_text )
							if audio_bytes is None:
								raise ValueError(
									'The text-to-speech model returned no audio output.' )
							st.session_state[ 'audio_output_bytes' ] = audio_bytes
							st.session_state[ 'audio_output' ] = ''
							st.session_state[ 'audio_input' ] = str( tts_text or '' ).strip( )
							append_audio_message( role='user', content=str( tts_text ).strip( ) )
							append_audio_message( role='assistant',
								content=('The requested speech audio was generated '
								         'successfully.') )
							st.audio( audio_bytes, format='audio/wav', loop=audio_loop,
								autoplay=audio_autoplay )
							provider_response = getattr( tts, 'response', None )
							if provider_response is not None:
								update_counters( provider_response )
						
						except Exception as e:
							st.error( f'Text-to-speech failed: {e}' )
			
			else:
				st.info( 'Select an Audio Mode to display the corresponding input controls.' )
		
		# ------- Audio Recording -------
		with center_audio:
			recording = st.audio_input( label='Record Audio', key='audio_recording',
				sample_rate=audio_rate or 16000, disabled=audio_task not in ( 'Transcribe', 'Translate' ) )

			if recording is not None:
				
				st.audio( recording.getvalue( ), format='audio/wav', start_time=audio_start,
					end_time=audio_end, loop=audio_loop, autoplay=False )
				
				if audio_task in ('Transcribe', 'Translate'):
					if st.button( label=f'Run Recorded {audio_task}', key='audio_recorded_run',
							width='stretch' ):
						with st.spinner( f'{audio_task}ing recording…' ):
							record_path = None
							try:
								record_path = save_temp( recording )
								if not record_path:
									raise ValueError( 'The recorded audio could not be prepared.' )
								
								result = run_audio_task( record_path )
								if result is None or not str( result ).strip( ):
									raise ValueError(
										f'The {audio_task.lower( )} model returned no output.' )
								
								result_text = str( result ).strip( )
								st.session_state[ 'audio_output' ] = result_text
								st.session_state[ 'audio_output_bytes' ] = None
								append_audio_message( role='user',
									content=f'{audio_task} the recorded audio.' )
								
								append_audio_message( role='assistant', content=result_text )
								st.text_area( label=f'Recorded {audio_task}', value=result_text,
									height=220, disabled=True,
									key=f'audio_recorded_result_{audio_task}' )
								
								try:
									provider_response = (getattr( transcriber, 'response',
										None ) if audio_task == 'Transcribe' else getattr(
										translator, 'response', None ))
									
									update_counters( provider_response )
								except Exception:
									pass
							
							except Exception as e:
								st.error( f'Recorded {audio_task.lower( )} failed: {e}' )
							finally:
								if record_path:
									Path( record_path ).unlink( missing_ok=True )
				elif audio_task == 'Text-to-Speech':
					st.caption( 'Recorded audio is not used by the Text-to-Speech workflow.' )
				else:
					st.caption( 'Select Transcribe or Translate to process the recording.' )
		
		# ------- Audio Output --------
		with right_audio:
			st.caption( 'Audio Output' )
			if st.session_state.get( 'audio_output_bytes' ) is not None:
				st.audio( st.session_state[ 'audio_output_bytes' ], format='audio/wav',
					start_time=audio_start, end_time=audio_end, loop=audio_loop,
					autoplay=audio_autoplay )
			
			elif (isinstance( st.session_state.get( 'audio_output' ), str ) and st.session_state[
				'audio_output' ].strip( )):
				if audio_task == 'Transcribe':
					output_label = 'Transcript'
				elif audio_task == 'Translate':
					output_label = 'Translation'
				else:
					output_label = 'Output'
				
				st.text_area( label=output_label, value=st.session_state[ 'audio_output' ],
					height=300, disabled=True, key='audio_output_display' )
			
			else:
				data = cfg.AUDIO_TEST_FILE
				if data is not None:
					if isinstance( audio_rate, int ) and audio_rate > 0:
						st.audio( data, sample_rate=audio_rate, start_time=audio_start,
							end_time=audio_end, format='wav', width='stretch', loop=audio_loop,
							autoplay=audio_autoplay )
					else:
						st.audio( data, start_time=audio_start, end_time=audio_end, format='wav',
							width='stretch', loop=audio_loop, autoplay=audio_autoplay )
				else:
					st.info( 'No audio output is currently available.' )
		
		st.markdown( cfg.BLUE_DIVIDER, unsafe_allow_html=True )
		
		# ------------------------------------------------------------------
		# Conversation History
		# ------------------------------------------------------------------
		for message in st.session_state.get( 'audio_messages', [ ] ):
			if not isinstance( message, dict ):
				continue
			
			message_role = str( message.get( 'role', 'assistant' ) or 'assistant' ).strip( )
			message_content = str( message.get( 'content', '' ) or '' ).strip( )
			if not message_content:
				continue
			
			message_avatar = cfg.JENI if message_role == 'assistant' else None
			with st.chat_message( message_role, avatar=message_avatar ):
				st.markdown( message_content )
		
		# ------------------------------------------------------------------
		# Chat Input
		# ------------------------------------------------------------------
		if audio_task == 'Text-to-Speech':
			audio_chat_placeholder = 'Enter text to synthesize …'
		elif audio_task == 'Transcribe':
			audio_chat_placeholder = 'Enter optional transcription instructions …'
		elif audio_task == 'Translate':
			audio_chat_placeholder = 'Enter optional translation instructions …'
		else:
			audio_chat_placeholder = 'Select an Audio Mode, then enter a request …'
		
		audio_prompt = st.chat_input( audio_chat_placeholder, key='audio_chat_input' )
		if audio_prompt is not None and str( audio_prompt ).strip( ):
			audio_prompt = str( audio_prompt ).strip( )
			append_audio_message( role='user', content=audio_prompt )
			st.session_state[ 'audio_input' ] = audio_prompt
			if audio_task == 'Text-to-Speech':
				with st.chat_message( 'assistant', avatar=cfg.JENI ):
					with st.spinner( 'Synthesizing speech…' ):
						try:
							audio_bytes = run_text_to_speech( audio_prompt )
							if audio_bytes is None:
								raise ValueError(
									'The text-to-speech model returned no audio output.' )
							
							st.session_state[ 'audio_output_bytes' ] = audio_bytes
							st.session_state[ 'audio_output' ] = ''
							st.audio( audio_bytes, format='audio/wav',
								loop=bool( st.session_state.get( 'audio_loop', False ) ),
								autoplay=bool( st.session_state.get( 'audio_autoplay', False ) ) )
							
							response_message = 'The requested speech audio generated successfully.'
							st.markdown( response_message )
							append_audio_message( role='assistant', content=response_message )
							
							provider_response = getattr( tts, 'response', None )
							if provider_response is not None:
								update_counters( provider_response )
						
						except Exception as e:
							st.error( f'Text-to-speech failed: {e}' )
			
			elif audio_task in ('Transcribe', 'Translate'):
				st.session_state[ 'audio_chat_instruction' ] = audio_prompt
				response_message = (f'The instruction was saved for the next '
				                    f'{audio_task.lower( )} '
				                    'request. Upload or record audio and run the selected task.')
				
				append_audio_message( role='assistant', content=response_message )
				st.rerun( )
			
			else:
				response_message = ('Select Transcribe, Translate, or Text-to-Speech ')
				append_audio_message( role='assistant', content=response_message )
				st.rerun( )
		
		# ------------------------------------------------------------------
		# Conversation and Output Controls
		# ------------------------------------------------------------------
		clear_c1, clear_c2 = st.columns( [ 0.5, 0.5 ] )
		with clear_c1:
			st.button( label='Clear Messages', key='audio_clear_messages', width='stretch',
				on_click=clear_audio_messages )
		
		with clear_c2:
			st.button( label='Clear Output', key='audio_clear_output', width='stretch',
				on_click=clear_audio_output )
		
		# ------------------------------------------------------------------
		# Task Guidance
		# ------------------------------------------------------------------
		if audio_task == 'Text-to-Speech':
			st.info( 'Enter text through the chat input or the text box to generate speech '
			         'audio.' )
		elif audio_task in ('Transcribe', 'Translate'):
			st.info( 'Enter optional task instructions through the chat input, then use either '
			         'an uploaded file or a recording to run the selected audio task.' )
		else:
			st.info( 'Select Transcribe, Translate, or Text-to-Speech to begin.' )

# ======================================================================================
# EMBEDDINGS MODE
# ======================================================================================
elif mode == 'Embedding':
	embedding_model = st.session_state.get( 'embedding_model', '' )
	embeddings_dimensions = st.session_state.get( 'embeddings_dimensions', 0 )
	embeddings_chunk_size = st.session_state.get( 'embeddings_chunk_size', 0 )
	embeddings_overlap_amount = st.session_state.get( 'embeddings_overlap_amount', 0 )
	embeddings_encoding = st.session_state.get( 'embeddings_encoding_format', '' )
	embeddings_input = st.session_state.get( 'embeddings_input_text', '' )
	embedding = Embeddings( )
	
	def reset_embedding_configuration( ) -> None:
		"""Reset Embeddings Mode configuration.

		Purpose:
			Removes the model, dimensions, encoding, chunking, overlap, and input widget values
			so their defaults are restored during the next Streamlit rerun.

		Returns:
			None: This function updates Streamlit session state through side effects.
		"""
		for key in [ 'embedding_model', 'embeddings_dimensions', 'embeddings_encoding_format',
			'embeddings_input_text', 'embeddings_overlap_amount', 'embeddings_chunk_size' ]:
			st.session_state.pop( key, None )
	
	def reset_embedding_results( ) -> None:
		"""Reset Embeddings Mode results.

		Purpose:
			Removes generated vectors, source chunks, tabular results, metrics, and input text
			from Streamlit session state.

		Returns:
			None: This function updates Streamlit session state through side effects.
		"""
		for key in [ 'embeddings', 'embeddings_chunks', 'embeddings_df', 'embeddings_input_text',
			'embedding_metrics' ]:
			st.session_state.pop( key, None )
	
	# ------------------------------------------------------------------
	# Main Chat UI
	# ------------------------------------------------------------------
	emb_left, emb_center, emb_right = st.columns( [ 0.025, 0.95, 0.025 ] )
	with emb_center:
		st.subheader( '🔢 Embeddings', help=cfg.EMBEDDINGS_API )
		st.divider( )
		
		with st.expander( label='Configuration', icon='🎚️', expanded=False, width='stretch' ):
			emb_c1, emb_c2, emb_c3, emb_c4, emb_c5 = st.columns( [ 0.20, 0.20, 0.20, 0.20, 0.20 ],
				border=True, gap='xxsmall' )
			
			# ---------  Model --------
			with emb_c1:
				embedding_models = list( embedding.model_options )
				st.selectbox( label='Embedding Model:', options=embedding_models,
					help='REQUIRED. Embedding model used by the AI', key='embedding_model',
					index=None, placeholder='Options' )
				
				embedding_model = st.session_state.get( 'embedding_model', '' )
			
			# ---------  Encoding --------
			with emb_c2:
				encoding_options = list( embedding.encoding_options )
				st.selectbox( label='Encoding Format:', options=encoding_options,
					key='embeddings_encoding_format',
					help='REQUIRED. The format returned by the embeddings API.', index=None,
					placeholder='Options' )
				
				embeddings_encoding = st.session_state.get( 'embeddings_encoding_format', '' )
			
			# ---------  Dimensions --------
			with emb_c3:
				st.select_slider( label='Dimensions', options=[ 0, *range( 128, 3073 ) ],
					key='embeddings_dimensions',
					help='Choose 128–3072 dimensions. Zero uses the model default.', width='stretch' )
				
				embeddings_dimensions = st.session_state.get( 'embeddings_dimensions', 0 )
			
			# ---------  Size --------
			with emb_c4:
				st.slider( label='Chunk Size', min_value=0, max_value=2000, step=50,
					key='embeddings_chunk_size',
					value=int( st.session_state.get( 'embeddings_chunk_size', 0 ) ),
					help='Maximum tokens per chunk. Zero embeds the complete text.' )
				
				embeddings_chunk_size = st.session_state.get( 'embeddings_chunk_size', 0 )
			
			# ---------  Overlap --------
			with emb_c5:
				limit = min( 1000, max( 0, embeddings_chunk_size - 50 ) )
				if st.session_state.get( 'embeddings_overlap_amount', 0 ) > limit:
					st.session_state[ 'embeddings_overlap_amount' ] = limit
				st.slider( label='Overlap Amount', min_value=0, max_value=max( 50, limit ),
					step=50, disabled=not limit,
					key='embeddings_overlap_amount',
					help='The number of tokens spanning two chunks for embedding '
					     'segmentation.' )
				
				embeddings_overlap_amount = st.session_state.get( 'embeddings_overlap_amount', 0 )
			
			# ---------  Reset --------
			if st.button( label='Reset', key='embedding_reset', width='stretch', icon='🔄' ):
				reset_embedding_configuration( )
				st.rerun( )
		
		# ------------------------------------------------------------------
		# Main UI — Embedding execution
		# ------------------------------------------------------------------
		embeddings_input = st.text_area( 'Text to embed', key='embeddings_input_text' )
		btn_left, btn_right = st.columns( [ 0.50, 0.50 ] )
		with btn_left:
			embed_clicked = st.button( 'Embed', width='stretch', key='embedding_set', icon='⚡' )
			
			if embed_clicked:
				if not embeddings_input or not embeddings_input.strip( ):
					st.warning( 'Enter text before creating embeddings.' )
				
				elif not embedding_model:
					st.warning( 'Select an embedding model.' )
				
				elif not embeddings_encoding:
					st.warning( 'Select an encoding format.' )
				
				else:
					with st.spinner( 'Embedding…' ):
						try:
							# ----------------------------------------------------------
							# Normalize + Chunk
							# ----------------------------------------------------------
							normalized_text = normalize_text( embeddings_input )
							
							if embeddings_chunk_size > 0:
								chunks = chunk_text( normalized_text,
									max_tokens=embeddings_chunk_size, overlap=embeddings_overlap_amount )
							else:
								chunks = [ normalized_text ]
							
							# ----------------------------------------------------------
							# Create Embeddings
							# ----------------------------------------------------------
							vectors = embedding.create( text=chunks, model=embedding_model,
								dimensions=embeddings_dimensions,
								encoding_format=embeddings_encoding,
								task_type='RETRIEVAL_DOCUMENT' )
							
							if (vectors is None or not isinstance( vectors, list ) or not vectors):
								raise ValueError( 'Gemini returned no embedding vectors.' )
							# ----------------------------------------------------------
							# Persist Results
							# ----------------------------------------------------------
							st.session_state[ 'embeddings' ] = vectors
							st.session_state[ 'embeddings_chunks' ] = chunks
							
							# ----------------------------------------------------------
							# Display Summary
							# ----------------------------------------------------------
							if isinstance( vectors[ 0 ], list ):
								vector_dimension = len( vectors[ 0 ] )
								st.write( 'Chunks:', len( vectors ) )
								st.write( 'Vector dimension:', vector_dimension )
							else:
								st.write( 'Chunks:', 1 )
								st.write( 'Vector dimension:', len( vectors ) )
							
							# ----------------------------------------------------------
							# Token Counters
							# ----------------------------------------------------------
							if embedding.response is not None:
								update_counters( embedding.response )
						
						except Exception as e:
							exception = Error( e )
							exception.module = 'app'
							exception.cause = 'Embeddings Mode'
							exception.method = 'Embedding execution workflow'
							Logger( ).write( exception )
							st.error( f'Embedding failed: {exception.info}' )
		
		with btn_right:
			if st.button( 'Reset', width='stretch', key='input_text_reset', icon='🔄' ):
				reset_embedding_results( )
				st.rerun( )
		
		st.markdown( cfg.BLUE_DIVIDER, unsafe_allow_html=True )
		
		# ------------------------------------------------------------------
		# TEXT METRICS
		# ------------------------------------------------------------------
		embeddings_input = str( st.session_state.get( 'embeddings_input_text', '' ) or '' ).strip( )
		if embeddings_input:
			words = embeddings_input.split( )
			total_words = len( words )
			unique_words = len( set( words ) )
			char_count = len( embeddings_input )
			token_count = count_tokens( embeddings_input )
			ttr = (unique_words / total_words if total_words > 0 else 0.0)
			
			col_m1, col_m2, col_m3, col_m4, col_m5 = st.columns( 5, border=True )
			col_m1.metric( 'Tokens', token_count )
			col_m2.metric( 'Words', total_words )
			col_m3.metric( 'Unique Words', unique_words )
			col_m4.metric( 'TTR', f'{ttr:.3f}' )
			col_m5.metric( 'Characters', char_count )
			
			st.session_state[ 'embedding_metrics' ] = { 'tokens': token_count, 'words':
				total_words, 'unique_words': unique_words, 'ttr': ttr, 'characters': char_count, }
		
		# ------------------------------------------------------------------
		# EMBEDDING DATAFRAME (Dimension-Safe)
		# ------------------------------------------------------------------
		if 'embeddings' in st.session_state:
			embedding_vectors = st.session_state[ 'embeddings' ]
			
			if isinstance( embedding_vectors, list ) and embedding_vectors:
				if not isinstance( embedding_vectors[ 0 ], list ):
					embedding_vectors = [ embedding_vectors ]
				
				df_embedding = pd.DataFrame( embedding_vectors,
					columns=[ f'dim_{index}' for index in range( len( embedding_vectors[ 0 ] ) ) ] )
				
				st.session_state[ 'embeddings_df' ] = df_embedding
				
				st.data_editor( df_embedding, use_container_width=True, hide_index=True,
					key='embedding_vectors' )

# ======================================================================================
# DOCUMENTS MODE
# ======================================================================================
elif mode == 'Document Q&A':
	docqna_model = st.session_state.get( 'docqna_model', '' )
	docqna_number = st.session_state.get( 'docqna_number', 0 )
	docqna_max_calls = st.session_state.get( 'docqna_max_calls', 0 )
	docqna_max_searches = st.session_state.get( 'docqna_max_searches', 0 )
	docqna_max_tokens = st.session_state.get( 'docqna_max_tokens', 0 )
	docqna_top_percent = st.session_state.get( 'docqna_top_percent', 0.0 )
	docqna_top_k = st.session_state.get( 'docqna_top_k', 0 )
	docqna_freq = st.session_state.get( 'docqna_frequency_penalty', 0.0 )
	docqna_presence = st.session_state.get( 'docqna_presence_penalty', 0.0 )
	docqna_temperature = st.session_state.get( 'docqna_temperature', 0.0 )
	docqna_stream = st.session_state.get( 'docqna_stream', False )
	docqna_parallel_tools = st.session_state.get( 'docqna_parallel_tools', False )
	docqna_store = st.session_state.get( 'docqna_store', False )
	docqna_background = st.session_state.get( 'docqna_background', False )
	docqna_reasoning = st.session_state.get( 'docqna_reasoning', '' )
	docqna_resolution = st.session_state.get( 'docqna_resolution', '' )
	docqna_media_resolution = st.session_state.get( 'docqna_media_resolution', '' )
	docqna_response_format = st.session_state.get( 'docqna_response_format', '' )
	docqna_tool_choice = st.session_state.get( 'docqna_tool_choice', '' )
	docqna_content = st.session_state.get( 'docqna_content', '' )
	docqna_input = st.session_state.get( 'docqna_input', '' )
	docqna_tools = st.session_state.get( 'docqna_tools', [ ] )
	docqna_modalities = st.session_state.get( 'docqna_modalities', [ ] )
	docqna_context = st.session_state.get( 'docqna_context', [ ] )
	docqna_include = st.session_state.get( 'docqna_include', [ ] )
	docqna_domains = st.session_state.get( 'docqna_domains', [ ] )
	docqna_stops = st.session_state.get( 'docqna_stops', '' )
	docqna_files = st.session_state.get( 'docqna_files' )
	docqna_uploaded = st.session_state.get( 'docqna_uploaded' )
	docqna_messages = st.session_state.get( 'docqna_messages' )
	docqna_active_docs = st.session_state.get( 'docqna_active_docs' )
	docqna_source = st.session_state.get( 'docqna_source' )
	docqna_multi_mode = st.session_state.get( 'docqna_multi_mode' )
	docqna = Files( )
	
	# ------------------------------------------------------------------
	#  DOCQNA SETTINGS
	# ------------------------------------------------------------------
	if st.session_state.get( 'clear_instructions' ):
		st.session_state[ 'docqna_system_instructions' ] = ''
		st.session_state[ 'clear_docqa_instructions' ] = False
		st.session_state[ 'clear_instructions' ] = False
	
	# ------------------------------------------------------------------
	# Main Chat UI
	# ------------------------------------------------------------------
	left, center, right = st.columns( [ 0.025, 0.95, 0.025 ] )
	with center:
		st.subheader( '📓 Document Q & A', help=cfg.DOCUMENT_Q_AND_A )
		st.divider( )
		
		# ------------------------------------------------------------------
		# Expander - Mind Controls
		# ------------------------------------------------------------------
		with st.expander( label='Mind Controls', icon='🧠', expanded=False, width='stretch' ):
			
			# -------- LLM Settings ----------
			with st.expander( label='LLM Settings', icon='🧊', expanded=False, width='stretch' ):
				llm_c1, llm_c2, llm_c3, llm_c4, llm_c5 = st.columns(
					[ 0.20, 0.20, 0.20, 0.20, 0.20 ], border=True, gap='xxsmall' )
				
				# ---------- Model ------------
				with llm_c1:
					document_chat = Chat( )
					model_options = document_chat.model_options
					set_docqna_model = st.selectbox( label='Select Model', options=model_options,
						key='docqna_model', placeholder='Options', index=None,
						help='REQUIRED. Text Generation model used by the AI', )
					
					docqna_model = st.session_state[ 'docqna_model' ]
				
				# ---------- Include ------------
				with llm_c2:
					include_options = list( docqna.include_options )
					set_docqna_include = st.multiselect( disabled=True, label='Include', options=include_options,
						key='docqna_include', help=cfg.INCLUDE, placeholder='Options' )
					
					docqna_include = [ d.strip( ) for d in set_docqna_include if d.strip( ) ]
					docqna_include = st.session_state[ 'docqna_include' ]
				
				# ---------- Allowed Domains ------------
				with llm_c3:
					set_docqna_domains = st.text_input( disabled=True, label='Allowed Domains',
						key='docqna_domains_input',
						value=','.join( st.session_state.get( 'docqna_domains', [ ] ) ),
						help=cfg.ALLOWED_DOMAINS, width='stretch', placeholder='Enter Domains' )
					
					docqna_domains = [ d.strip( ) for d in set_docqna_domains.split( ',' ) if
						d.strip( ) ]
					
					st.session_state[ 'docqna_domains' ] = docqna_domains
				
				# ---------- Reasoning/Thinking Level ------------
				with llm_c4:
					document_chat.model = docqna_model or document_chat.model
					reasoning_options = document_chat.reasoning_options
					set_docqna_reasoning = st.selectbox( label='Thinking Level',
						options=reasoning_options, key='docqna_reasoning', help=cfg.REASONING,
						index=None, placeholder='Options' )
					
					docqna_reasoning = st.session_state[ 'docqna_reasoning' ]
				
				# ---------- Media Resolution ------------
				with llm_c5:
					media_options = list( docqna.media_options )
					set_media_resolution = st.selectbox( label='Media Resolution',
						options=media_options, disabled=True, key='docqna_media_resolution', help=cfg.REASONING,
						index=None, placeholder='Options' )
					
					media_resolution = st.session_state[ 'docqna_media_resolution' ]
				
				# ---------- Reset Settings ------------
				if st.button( label='Reset', key='docqna_model_reset', width='stretch',
						icon='🔄' ):
					for key in [ 'docqna_model', 'docqna_include', 'docqna_domains',
						'docqna_reasoning', 'docqna_media_resolution' ]:
						if key in st.session_state:
							del st.session_state[ key ]
					
					st.rerun( )
			
			# -------- Inference Settings ----------
			with st.expander( label='Inference Settings', icon='🎚️', expanded=False,
					width='stretch' ):
				prm_c1, prm_c2, prm_c3, prm_c4, prm_c5 = st.columns(
					[ 0.20, 0.20, 0.20, 0.20, 0.20 ], border=True, gap='xxsmall' )
				
				# ---------- Top-P ------------
				with prm_c1:
					set_docqna_top_p = st.slider( disabled=True, label='Top-P', min_value=0.0,
						max_value=1.0,
						value=float( st.session_state.get( 'docqna_top_percent', 0.0 ) ),
						step=0.01,
						help=cfg.TOP_P, key='docqna_top_percent' )
					
					docqna_top_percent = st.session_state[ 'docqna_top_percent' ]
				
				# ---------- Frequency ------------
				with prm_c2:
					set_docqna_freq = st.slider( label='Frequency Penalty', min_value=-2.0,
						max_value=2.0,
						value=float( st.session_state.get( 'docqna_frequency_penalty', 0.0 ) ),
						step=0.01, help=cfg.FREQUENCY_PENALTY, disabled=True, key='docqna_frequency_penalty' )
					
					docqna_fequency = st.session_state[ 'docqna_frequency_penalty' ]
				
				# ---------- Presence ------------
				with prm_c3:
					set_docqna_presence = st.slider( label='Presense Penalty', min_value=-2.0,
						max_value=2.0,
						value=float( st.session_state.get( 'docqna_presence_penalty', 0.0 ) ),
						step=0.01, help=cfg.PRESENCE_PENALTY, disabled=True, key='docqna_presence_penalty' )
					
					docqna_presence = st.session_state[ 'docqna_presence_penalty' ]
				
				# ---------- Temperature ------------
				with prm_c4:
					set_docqna_temperature = st.slider( disabled=True, label='Temperature', min_value=0.0,
						max_value=1.0,
						value=float( st.session_state.get( 'docqna_temperature', 0.0 ) ),
						step=0.01,
						help=cfg.TEMPERATURE, key='docqna_temperature' )
					
					docqna_temperature = st.session_state[ 'docqna_temperature' ]
				
				# ---------- Top-K ------------
				with prm_c5:
					set_docqna_topk = st.slider( label='Top K', min_value=0, max_value=20,
						value=int( st.session_state.get( 'docqna_top_k', 0 ) ), step=1,
						help=cfg.TOP_K, disabled=True, key='docqna_top_k' )
					
					docqna_top_k = st.session_state[ 'docqna_top_k' ]
				
				# ---------- Reset Settings ------------
				if st.button( label='Reset', key='docqna_inference_reset', width='stretch',
						icon='🔄' ):
					for key in [ 'docqna_top_percent', 'docqna_frequency_penalty',
						'docqna_presence_penalty', 'docqna_temperature', 'docqna_top_k', ]:
						if key in st.session_state:
							del st.session_state[ key ]
					
					st.rerun( )
			
			# -------- Tool Settings ----------
			with st.expander( label='Tool Settings', icon='🛠️', expanded=False, width='stretch' ):
				tool_c1, tool_c2, tool_c3, tool_c4, tool_c5 = st.columns(
					[ 0.20, 0.20, 0.20, 0.20, 0.20 ], border=True, gap='xxsmall' )
				
				# ---------- Number/Candidates ------------
				with tool_c1:
					set_docqna_number = st.slider( label='Candidates', min_value=0, max_value=50,
						value=int( st.session_state.get( 'docqna_number', 0 ) ), step=1,
						help='Optional. Upper limit on the responses returned by the model',
						disabled=True, key='docqna_number' )
					
					docqna_number = st.session_state[ 'docqna_number' ]
				
				# ---------- Max Calls ------------
				with tool_c2:
					set_docqna_calls = st.slider( disabled=True, label='Max Tool Calls', min_value=0,
						max_value=10,
						value=int( st.session_state.get( 'docqna_max_calls', 0 ) ), step=1,
						help=cfg.MAX_TOOL_CALLS, key='docqna_max_calls' )
					
					docqna_max_calls = st.session_state[ 'docqna_max_calls' ]
				
				# ---------- Choice/Calling Mode ------------
				with tool_c3:
					choice_options = list( docqna.choice_options )
					set_docqna_choice = st.selectbox( disabled=True, label='Calling Mode', options=choice_options,
						key='docqna_tool_choice', help=cfg.CHOICE, index=None,
						placeholder='Options' )
					
					docqna_tool_choice = st.session_state[ 'docqna_tool_choice' ]
				
				# ---------- Tools ------------
				with tool_c4:
					tool_options = list( docqna.tool_options )
					set_docqna_tools = st.multiselect( disabled=True, label='Available Tools',
						options=tool_options, key='docqna_tools', help=cfg.TOOLS,
						placeholder='Options' )
					
					docqna_tools = [ d.strip( ) for d in set_docqna_tools if d.strip( ) ]
					docqna_tools = st.session_state[ 'docqna_tools' ]
				
				# ---------- Modalities ------------
				with tool_c5:
					modality_options = list( docqna.modality_options )
					set_docqna_modalities = st.multiselect( label='Response Modalities',
						options=modality_options, key='docqna_modalities',
						help='Optional. Modality of the response', placeholder='Options' )
					
					docqna_modalities = [ d.strip( ) for d in set_docqna_modalities if d.strip( ) ]
					docqna_modalities = st.session_state[ 'docqna_modalities' ]
				
				# ---------- Reset Settings ------------
				if st.button( label='Reset', key='docqna_tools_reset', width='stretch',
						icon='🔄' ):
					for key in [ 'docqna_parallel_tools', 'docqna_tool_choice', 'docqna_number',
						'docqna_tools', 'docqna_max_calls', 'docqna_modalities' ]:
						if key in st.session_state:
							del st.session_state[ key ]
					
					st.rerun( )
			
			# -------- Respose Settings ----------
			with st.expander( label='Response Settings', icon='↔️', expanded=False,
					width='stretch' ):
				resp_c1, resp_c2, resp_c3, resp_c4, resp_c5 = st.columns(
					[ 0.20, 0.20, 0.20, 0.20, 0.20 ], border=True, gap='xxsmall' )
				
				# ---------- Stream ------------
				with resp_c1:
					set_docqna_stream = st.toggle( label='Stream', key='docqna_stream',
						help=cfg.STREAM )
					
					docqna_stream = st.session_state[ 'docqna_stream' ]
				
				# ---------- Store ------------
				with resp_c2:
					set_docqna_store = st.toggle( disabled=True, label='Store', key='docqna_store',
						help=cfg.STORE )
					
					docqna_store = st.session_state[ 'docqna_store' ]
				
				# ---------- Background ------------
				with resp_c3:
					set_docqna_background = st.toggle( disabled=True, label='Background', key='docqna_background',
						help=cfg.BACKGROUND_MODE )
					
					docqna_background = st.session_state[ 'docqna_background' ]
				
				# ---------- Stops ------------
				with resp_c4:
					set_docqna_stops = st.text_input( label='Stop Sequences', key='docqna_stops',
						help=cfg.STOP_SEQUENCE, width='stretch', placeholder='Enter Stops' )
						
				# ---------- Max Tokens ------------
				with resp_c5:
					set_docqna_tokens = st.slider( label='Max Tokens', min_value=0,
						max_value=100000,
						value=int( st.session_state.get( 'docqna_max_tokens', 0 ) ), step=500,
						help=cfg.MAX_OUTPUT_TOKENS, key='docqna_max_tokens' )
					
					docqna_tokens = st.session_state[ 'docqna_max_tokens' ]
				
				# ---------- Reset Settings ------------
				if st.button( label='Reset', key='docqna_response_reset', width='stretch',
						icon='🔄' ):
					for key in [ 'docqna_stream', 'docqna_store', 'docqna_background',
						'docqna_stops', 'docqna_max_tokens' ]:
						if key in st.session_state:
							del st.session_state[ key ]
					# If using separated UI key for stops
					if 'docqna_stops_input' in st.session_state:
						del st.session_state[ 'docqna_stops_input' ]
					
					st.rerun( )
		
		# ------------------------------------------------------------------
		# Expander - System Instructions
		# ------------------------------------------------------------------
		render_system_prompt_expander( state_prefix='docqna',
			instruction_key='docqna_system_instructions',
			allowed_categories=DOCQNA_PROMPT_CATEGORIES, label='System Instructions', height=135 )
		
		# ------------------------------------------------------------------
		# Document Loading
		# ------------------------------------------------------------------
		with st.expander( label='Document Loading', icon='📥', expanded=False, width='stretch' ):
			doc_left, doc_right = st.columns( [ 0.2, 0.8 ], border=True )
			with doc_left:
				revision = st.session_state.get( 'docqna_upload_revision', 0 )
				docqna_uploaded = st.file_uploader( 'Upload', type=[ 'pdf', 'txt', 'md', 'docx' ],
					accept_multiple_files=False, key=f'docqna_upload_{revision}' )
				unload = st.button( label='Unload Document', width='stretch' )
				documents = { }
				if docqna_uploaded is not None and not unload:
					documents[ docqna_uploaded.name ] = docqna_uploaded.getvalue( )

				if documents != st.session_state.get( 'doc_bytes' ) or unload:
					connection = st.session_state.pop( 'docqna_connection', None )
					if connection is not None:
						connection.close( )
					st.session_state.update( doc_bytes=documents, docqna_active_docs=[ ],
						docqna_text='', docqna_fingerprint='', docqna_chunk_count=0,
						docqna_vec_ready=False, docqna_fallback_rows=[ ], docqna_messages=[ ],
						docqna_gemini_history=[ ], docqna_context=[ ] )
					if unload:
						st.session_state[ 'docqna_upload_revision' ] = revision + 1
						st.rerun( )

				if documents:
					name = docqna_uploaded.name
					if not st.session_state.get( 'docqna_text' ):
						try:
							if name.lower( ).endswith( '.pdf' ):
								document_text = extract_text( documents[ name ] )
							else:
								tmp_path = save_temp( docqna_uploaded )
								if not tmp_path:
									raise ValueError( 'Unable to prepare document.' )
								try:
									document_text = docqna.build_document_block( tmp_path )[ 'text' ]
								finally:
									Path( tmp_path ).unlink( missing_ok=True )
							if not document_text.strip( ):
								raise ValueError( 'The document has no extractable text.' )
							st.session_state[ 'docqna_text' ] = document_text
							st.session_state[ 'docqna_active_docs' ] = [ name ]
						except Exception as exc:
							st.error( f'Could not read document: {exc}' )
					if st.session_state.get( 'docqna_active_docs' ):
						st.success( f'{name} has been loaded!' )
				else:
					st.info( 'Load a document.' )
			with doc_right:
				if st.session_state.get( 'docqna_active_docs' ):
					if name.lower( ).endswith( '.pdf' ):
						st.pdf( documents[ name ], height=420 )
					else:
						with st.container( height=420 ):
							st.text( st.session_state[ 'docqna_text' ] )
		st.markdown( cfg.BLUE_DIVIDER, unsafe_allow_html=True )
		
		# ------------------------------------------------------------------
		# Document Q&A Conversation
		# ------------------------------------------------------------------
		for msg in st.session_state.get( 'docqna_messages', [ ] ):
			if not isinstance( msg, dict ):
				continue
			
			role = str( msg.get( 'role', 'assistant' ) or 'assistant' ).strip( )
			content = str( msg.get( 'content', '' ) or '' ).strip( )
			if not content:
				continue
			
			avatar = cfg.JENI if role == 'assistant' else None
			with st.chat_message( role, avatar=avatar ):
				st.markdown( content )
		
		# ------------------------------------------------------------------
		# Document Q&A Input
		# ------------------------------------------------------------------
		prompt = st.chat_input( 'Ask a question about the document', key='docqna_chat_input',
			disabled=not docqna_model or not st.session_state.get( 'docqna_active_docs' ) )
		if prompt is not None and str( prompt ).strip( ):
			prompt = str( prompt ).strip( )
			st.session_state[ 'docqna_messages' ].append( { 'role': 'user', 'content': prompt, } )
			with st.chat_message( 'assistant', avatar=cfg.JENI ):
				with st.spinner( 'Reviewing document…' ):
					try:
						stream_buffer = [ ]
						stream_placeholder = st.empty( )
						response = route_document_query( prompt )
						if response is None or not str( response ).strip( ):
							raise ValueError(
								'The Document Q&A request returned an empty response.' )
						
						response_text = str( response ).strip( )
						stream_placeholder.markdown( response_text )
						
						st.session_state[ 'docqna_messages' ].append(
							{ 'role': 'assistant', 'content': response_text, } )
						
						st.session_state[ 'last_answer' ] = response_text
					
					except Exception as e:
						st.session_state[ 'docqna_messages' ].pop( )
						exception = Error( e )
						exception.module = 'app'
						exception.cause = 'Document Q&A'
						exception.method = ('Document Q&A chat execution')
						Logger( ).write( exception )
						st.error( f'Document Q&A failed: {exception.info}' )
		
		# ------------------------------------------------------------------
		# Clear Messages
		# ------------------------------------------------------------------
		if st.button( label='Clear Messages', key='docqna_clear_messages', width='content',
				icon='🧹' ):
			st.session_state[ 'docqna_messages' ] = [ ]
			st.session_state[ 'docqna_gemini_history' ] = [ ]
			st.session_state[ 'docqna_context' ] = [ ]
			st.session_state[ 'last_answer' ] = ''
			st.session_state[ 'last_sources' ] = [ ]
			st.rerun( )

# ======================================================================================
# FILES API MODE
# ======================================================================================
elif mode == 'Files':
	files = Files( )
	files_model = st.session_state.get( 'files_model', '' )
	files_purpose = st.session_state.get( 'files_purpose', '' )
	files_type = st.session_state.get( 'files_type', '' )
	files_id = st.session_state.get( 'files_id', '' )
	files_url = st.session_state.get( 'files_url', '' )
	files_table = st.session_state.get( 'files_table', '' )
	files_messages = st.session_state.get( 'files_messages', [ ] )
	
	for key in [ 'files_domains', 'files_stops', 'files_includes', 'files_messages', ]:
		if key not in st.session_state:
			st.session_state[ key ] = [ ]
	# ------------------------------------------------------------------
	# Main Chat UI
	# ------------------------------------------------------------------
	left, center, right = st.columns( [ 0.025, 0.95, 0.025 ] )
	with center:
		st.subheader( '📚 Files API', help=cfg.FILES_API )
		st.divider( )
		
		# ------------------------------------------------------------------
		# Expander — Mind Controls
		# ------------------------------------------------------------------
		with st.expander( label='Mind Controls', icon='🧠', expanded=False, width='stretch' ):
			
			# -------- LLM Settings ----------
			with st.expander( label='LLM Settings', icon='🧊', expanded=False, width='stretch' ):
				llm_c1, llm_c2, llm_c3, llm_c4, llm_c5, llm_c6 = st.columns(
					[ 0.16, 0.16, 0.16, 0.16, 0.16, 0.16 ], border=True, gap='xxsmall' )
				
				# ---------- Model ------------
				with llm_c1:
					model_options = list( files.model_options )
					set_files_model = st.selectbox( label='Select Model', options=model_options,
						key='files_model', placeholder='Options', index=None,
						help='REQUIRED. Large Language Model used by the AI', )
					
					files_model = st.session_state[ 'files_model' ]
				
				# ---------- Reasoning ------------
				with llm_c2:
					reasoning_options = list( files.reasoning_options )
					set_files_reasoning = st.selectbox( disabled=True, label='Reasoning',
						options=reasoning_options, key='files_reasoning', help=cfg.REASONING,
						index=None, placeholder='Options' )
					
					files_reasoning = st.session_state[ 'files_reasoning' ]
				
				# ---------- Top-P ------------
				with llm_c3:
					set_files_top_p = st.slider( label='Top-P', min_value=0.0, max_value=1.0,
						step=0.01, help=cfg.TOP_P, key='files_top_percent' )
					
					files_top_percent = st.session_state[ 'files_top_percent' ]
				
				# ---------- Temperature ------------
				with llm_c4:
					set_files_temperature = st.slider( label='Temperature', min_value=0.0,
						max_value=2.0, step=0.01, help=cfg.TEMPERATURE, key='files_temperature' )
					
					files_temperature = st.session_state[ 'files_temperature' ]
				
				# ---------- Presense ------------
				with llm_c5:
					set_files_presence = st.slider( label='Presense Penalty', min_value=-2.0,
						max_value=2.0, step=0.01, help=cfg.PRESENCE_PENALTY,
						disabled=True, key='files_presence_penalty' )
					
					files_presence = st.session_state[ 'files_presence_penalty' ]
				
				# ---------- Frequency ------------
				with llm_c6:
					set_files_freq = st.slider( label='Frequency Penalty', min_value=-2.0,
						max_value=2.0, step=0.01, help=cfg.FREQUENCY_PENALTY,
						disabled=True, key='files_frequency_penalty' )
					
					files_fequency = st.session_state[ 'files_frequency_penalty' ]
				
				# ---------- Reset Model ------------
				if st.button( label='Reset', key='reset_files_model', width='stretch', icon='🔄' ):
					for key in [ 'files_model', 'files_temperature', 'files_presence_penalty',
						'files_reasoning', 'files_top_percent', 'files_frequency_penalty' ]:
						if key in st.session_state:
							del st.session_state[ key ]
					
					st.rerun( )
			
			# -------- Tool Settings ----------
			with st.expander( label='Tool Settings', icon='🛠️', expanded=False, width='stretch' ):
				tool_c1, tool_c2, tool_c3, tool_c4, tool_c5, tool_c6 = st.columns(
					[ 0.16, 0.16, 0.16, 0.16, 0.16, 0.16 ], border=True, gap='xxsmall' )
				
				# ---------- Max Calls ------------
				with tool_c1:
					set_files_calls = st.slider( disabled=True, label='Max Calls', min_value=0, max_value=10,
						value=int( st.session_state.get( 'files_max_calls', 0 ) ), step=1,
						help=cfg.MAX_TOOL_CALLS, key='files_max_calls' )
					
					files_max_calls = set_files_calls
				
				# ---------- Choice ------------
				with tool_c2:
					choice_options = list( files.choice_options )
					set_files_choice = st.selectbox( disabled=True, label='Choice', options=choice_options,
						key='files_tool_choice', help=cfg.CHOICE, index=None,
						placeholder='Options' )
					
					files_tool_choice = set_files_choice
				
				# ---------- Include ------------
				with tool_c3:
					include_options = list( files.include_options )
					set_files_include = st.multiselect( disabled=True, label='Include', options=include_options,
						key='files_include', help=cfg.INCLUDE, placeholder='Options' )
					
					files_include = [ str( include ).strip( ) for include in set_files_include if
						str( include ).strip( ) ]
				
				# ---------- Domains ------------
				with tool_c4:
					set_files_domains = st.text_input( disabled=True, label='Allowed Domains',
						key='files_domains_input',
						value=','.join( st.session_state.get( 'files_domains', [ ] ) ),
						help=cfg.ALLOWED_DOMAINS, width='stretch', placeholder='Enter Domains' )
					
					files_domains = [ domain.strip( ) for domain in set_files_domains.split( ',' )
						if domain.strip( ) ]
					
					st.session_state[ 'files_domains' ] = files_domains
				
				# ---------- Tools ------------
				with tool_c5:
					tool_options = list( files.tool_options )
					set_files_tools = st.multiselect( disabled=True, label='Tools', options=tool_options,
						key='files_tools', help=cfg.TOOLS, placeholder='Options' )
					
					files_tools = [ str( tool ).strip( ) for tool in set_files_tools if
						str( tool ).strip( ) ]
				
				# ---------- Background ------------
				with tool_c6:
					set_files_background = st.toggle( disabled=True, label='Background', key='files_background',
						help=cfg.BACKGROUND_MODE )
					
					files_background = set_files_background
				
				# ---------- Reset Tools ------------
				st.button( label='Reset', key='reset_files_tools', width='stretch',
					on_click=reset_files_tool_settings, icon='🔄' )
			
			# -------- Response Settings ----------
			with st.expander( label='Response Settings', icon='↔️', expanded=False,
					width='stretch' ):
				resp_c1, resp_c2, resp_c3, resp_c4, resp_c5, resp_c6 = st.columns(
					[ 0.16, 0.16, 0.16, 0.16, 0.16, 0.16 ], border=True, gap='xxsmall' )
				
				# ---------- Number ------------
				with resp_c1:
					set_files_number = st.slider( label='Number', min_value=0, max_value=50,
						value=int( st.session_state.get( 'files_number', 0 ) ), step=1,
						help='Optional. Upper limit on the responses returned by the model',
						disabled=True, key='files_number' )
					
					files_number = st.session_state[ 'files_number' ]
				
				# ---------- Stream ------------
				with resp_c2:
					set_files_stream = st.toggle( disabled=True, label='Stream', key='files_stream',
						help=cfg.STREAM )
					
					files_stream = st.session_state[ 'files_stream' ]
				
				# ---------- Store ------------
				with resp_c3:
					set_files_store = st.toggle( disabled=True, label='Store', key='files_store',
						help=cfg.STORE )
					files_store = st.session_state[ 'files_store' ]
				
				# ---------- Max Tokens ------------
				with resp_c4:
					set_files_tokens = st.slider( label='Max Tokens', min_value=0,
						max_value=100000,
						value=int( st.session_state.get( 'files_max_tokens', 0 ) ), step=500,
						help=cfg.MAX_OUTPUT_TOKENS, key='files_max_tokens' )
					files_tokens = st.session_state[ 'files_max_tokens' ]
				
				# ---------- Modalities------------
				with resp_c5:
					modality_options = list( files.modality_options )
					set_files_modalities = st.multiselect( disabled=True,
						label='Response Modalities', options=modality_options,
						key='files_modalities', help='Optional. Modality of the response',
						placeholder='Options' )
					files_modalities = [ d.strip( ) for d in set_files_modalities if d.strip( ) ]
					files_modalities = st.session_state[ 'files_modalities' ]
				
				# ---------- Stops ------------
				with resp_c6:
					set_files_stops = st.text_input( label='Stop Sequences',
						key='files_stops_input',
						value=','.join( st.session_state.get( 'files_stops', [ ] ) ),
						help=cfg.STOP_SEQUENCE, width='stretch', placeholder='Enter Stop Strings' )
					files_stops = [ d.strip( ) for d in set_files_stops.split( ',' ) if d.strip( )]
					st.session_state[ 'files_stops' ] = files_stops
				
				# ---------- Reset Reponse ------------
				if st.button( label='Reset', key='reset_files_response', width='stretch', icon='🔄' ):
					for key in [ 'files_stream', 'files_store', 'files_number', 'files_stops',
						'files_stops_input', 'files_tools', 'files_max_tokens', 'files_modalities' ]:
						if key in st.session_state:
							del st.session_state[ key ]
					
					st.rerun( )
		
		# ------------------------------------------------------------------
		# Expander — Files System Instructions
		# ------------------------------------------------------------------
		render_system_prompt_expander( state_prefix='files',
			instruction_key='files_system_instructions',
			allowed_categories=FILES_PROMPT_CATEGORIES,
			label='System Instructions', height=135 )
		
		# ------------------------------------------------------------------
		# Container — Files List/Upload
		# ------------------------------------------------------------------
		fls_c1, fls_c2 = st.columns( [ 0.4, 0.6 ], border=True )
		with fls_c1:
			if st.button( 'List Files' ):
				try:
					files_resp = files.list_files( )
					rows = [ { 'id': item.name, 'filename': item.display_name or item.name,
						'files_purpose': item.mime_type } for item in files_resp ]
					st.session_state.files_table = rows
				
				except Exception as exc:
					st.error( f'List files failed: {exc}' )
			
			files_list = st.session_state.get( 'files_table', [ ] )
			if files_list:
				file_ids = sorted( row[ 'id' ] for row in files_list if isinstance(
					row, dict ) and row[ 'id' ].startswith( 'files/' ) )
				
				sel = st.selectbox( label='Select File to Delete', options=file_ids, index=None,
					placeholder='Options' )
				
				if st.button( 'Delete File' ):
					if not sel:
						st.warning( 'Select a Gemini file.' )
					else:
						with st.spinner( 'Deleting file...' ):
							try:
								res = files.delete( sel )
								st.session_state.files_table = [ row for row in files_list if row[ 'id' ] != sel ]
								st.success( f'Delete result: {res}' )
							except Exception as exc:
								st.error( f'Delete failed: {exc}' )
		
		with fls_c2:
			uploaded_file = st.file_uploader( 'Upload file (server-side via Files API)',
				type=[ 'pdf', 'txt', 'md', 'docx', 'png', 'jpg', 'jpeg', ], )
			
			if uploaded_file is None:
				st.session_state.pop( 'files_upload_token', None )
			elif uploaded_file.file_id != st.session_state.get( 'files_upload_token' ):
				tmp_path = save_temp( uploaded_file )
				if not tmp_path:
					st.warning( 'The uploaded file could not be prepared.' )
				else:
					with st.spinner( 'Uploading to Files API...' ):
						try:
							fid = files.upload( tmp_path, name=uploaded_file.name ).name
							st.session_state[ 'files_upload_token' ] = uploaded_file.file_id
							st.success( f'Uploaded; file id: {fid}' )
						except Exception as exc:
							st.error( f"Upload failed: {exc}" )
						finally:
							Path( tmp_path ).unlink( missing_ok=True )
		
		st.markdown( cfg.BLUE_DIVIDER, unsafe_allow_html=True )
		
		# ---------------------------------------------------
		#                   MESSAGES
		# ---------------------------------------------------
		for msg in st.session_state.files_messages:
			with st.chat_message( msg[ 'role' ] ):
				st.markdown( msg[ 'content' ] )
		
		if prompt := st.chat_input( 'Ask a question about the files' ):
			st.session_state.files_messages.append( { 'role': 'user', 'content': prompt } )
			if not st.session_state.get( 'files_model' ) or uploaded_file is None:
				st.warning( 'Select a model and attach the file to query.' )
				st.session_state.files_messages.pop( )
				st.stop( )
			tmp_path = save_temp( uploaded_file )
			try:
				response = files.search( prompt=prompt, filepath=tmp_path,
					model=st.session_state[ 'files_model' ],
					temperature=st.session_state.get( 'files_temperature' ),
					top_p=st.session_state.get( 'files_top_percent' ),
					max_tokens=st.session_state.get( 'files_max_tokens' ),
					stops=[ item.strip( ) for item in
						st.session_state.get( 'files_stops_input', '' ).split( ',' ) if
						item.strip( ) ],
					instruct=st.session_state.get( 'files_system_instructions' ) )
			except Error as exception:
				st.error( f'File query failed: {exception.info}' )
				st.stop( )
			finally:
				if tmp_path:
					Path( tmp_path ).unlink( missing_ok=True )
			st.session_state.files_messages.append( { 'role': 'assistant', 'content': response } )
			st.rerun( )
		
		# --------  Reset Button
		if st.button( 'Clear Messages', icon='🧹' ):
			reset_state( )
			st.rerun( )

# ======================================================================================
# FILE SEARCH MODE
# ======================================================================================
elif mode == 'File Search Stores':
	stores_model = st.session_state.get( 'stores_model', '' )
	stores_format = st.session_state.get( 'stores_response_format', '' )
	stores_top_percent = st.session_state.get( 'stores_top_percent', 0.0 )
	stores_frequency = st.session_state.get( 'stores_frequency_penalty', 0.0 )
	stores_presence = st.session_state.get( 'stores_presence_penalty', 0.0 )
	stores_number = st.session_state.get( 'stores_number', 1 )
	stores_temperature = st.session_state.get( 'stores_temperature', 0.0 )
	stores_stream = st.session_state.get( 'stores_stream', False )
	stores_store = st.session_state.get( 'stores_store', False )
	stores_input = st.session_state.get( 'stores_input', [ ] )
	stores_reasoning = st.session_state.get( 'stores_reasoning', '' )
	stores_tool_choice = st.session_state.get( 'stores_tool_choice', '' )
	stores_messages = st.session_state.get( 'stores_messages', [ ] )
	stores_background = st.session_state.get( 'stores_background', False )
	stores_max_tokens = st.session_state.get( 'stores_max_tokens', 0 )
	stores_id = st.session_state.get( 'stores_id', '' )
	stores_system_instructions = st.session_state.get( 'stores_system_instructions', '' )
	searcher = FileSearch( )
	chat = Chat( )
	
	# ------- File Search Stores State Guards ---------
	if not isinstance( st.session_state.get( 'stores_messages' ), list ):
		st.session_state[ 'stores_messages' ] = [ ]
	
	if not isinstance( st.session_state.get( 'stores_input' ), list ):
		st.session_state[ 'stores_input' ] = [ ]
	
	if 'stores_system_instructions' not in st.session_state:
		st.session_state[ 'stores_system_instructions' ] = ''
	
	if 'stores_prompt_id' not in st.session_state:
		st.session_state[ 'stores_prompt_id' ] = None
	
	if 'stores_selected_label' not in st.session_state:
		st.session_state[ 'stores_selected_label' ] = ''
	
	# -------- File Search Stores Helpers --------
	def reset_stores_model_settings( ) -> None:
		"""Reset File Search Stores model settings.
		
		Purpose:
		    Removes the File Search Stores model, reasoning, and candidate controls so
		    Streamlit restores their initial values during the subsequent rerun.
		
		Returns:
		    None: This function updates Streamlit session state through side effects.
		"""
		try:
			for key in [ 'stores_model', 'stores_reasoning', 'stores_number' ]:
				st.session_state.pop( key, None )
		
		except Exception as e:
			exception = Error( e )
			exception.module = 'app'
			exception.cause = 'reset_stores_model_settings'
			exception.method = 'reset_stores_model_settings( ) -> None'
			Logger( ).write( exception )
			raise exception
	
	def reset_stores_inference_settings( ) -> None:
		"""Reset File Search Stores inference settings.
		
		Purpose:
		    Removes the File Search Stores sampling and penalty controls so Streamlit
		    restores their initial values during the subsequent rerun.
		
		Returns:
		    None: This function updates Streamlit session state through side effects.
		"""
		try:
			for key in [ 'stores_temperature', 'stores_top_percent', 'stores_frequency_penalty',
				'stores_presence_penalty' ]:
				st.session_state.pop( key, None )
		
		except Exception as e:
			exception = Error( e )
			exception.module = 'app'
			exception.cause = 'reset_stores_inference_settings'
			exception.method = 'reset_stores_inference_settings( ) -> None'
			Logger( ).write( exception )
			raise exception
	
	def reset_stores_response_settings( ) -> None:
		"""Reset File Search Stores response settings.
		
		Purpose:
		    Removes the File Search Stores output-token, response-format, and streaming
		    controls so Streamlit restores their initial values during the subsequent rerun.
		
		Returns:
		    None: This function updates Streamlit session state through side effects.
		"""
		try:
			for key in [ 'stores_max_tokens', 'stores_response_format', 'stores_stream' ]:
				st.session_state.pop( key, None )
		
		except Exception as e:
			exception = Error( e )
			exception.module = 'app'
			exception.cause = 'reset_stores_response_settings'
			exception.method = 'reset_stores_response_settings( ) -> None'
			Logger( ).write( exception )
			raise exception
	
	def clear_stores_messages( ) -> None:
		"""Clear File Search Stores conversation history.
		
		Purpose:
		    Removes File Search Stores user and assistant messages while preserving the
		    selected store, uploaded files, model controls, and system instructions.
		
		Returns:
		    None: This function updates Streamlit session state through side effects.
		"""
		try:
			st.session_state[ 'stores_messages' ] = [ ]
			st.session_state[ 'stores_input' ] = [ ]
			st.session_state[ 'last_answer' ] = ''
			st.session_state[ 'last_sources' ] = [ ]
		
		except Exception as e:
			exception = Error( e )
			exception.module = 'app'
			exception.cause = 'clear_stores_messages'
			exception.method = 'clear_stores_messages( ) -> None'
			Logger( ).write( exception )
			raise exception
	
	def on_stores_prompt_change( ) -> None:
		"""Load the selected File Search Stores prompt.
		
		Purpose:
		    Retrieves the selected prompt by its stable database ID and copies its Text value
		    into the File Search Stores system-instruction control.
		
		Returns:
		    None: This function updates Streamlit session state through side effects.
		"""
		try:
			load_prompt_into_state( prompt_id_key='stores_prompt_id',
				instruction_key='stores_system_instructions' )
		
		except Exception as e:
			exception = Error( e )
			exception.module = 'app'
			exception.cause = 'on_stores_prompt_change'
			exception.method = 'on_stores_prompt_change( ) -> None'
			Logger( ).write( exception )
			raise exception
	
	def clear_stores_prompt( ) -> None:
		"""Clear the File Search Stores prompt.
		
		Purpose:
		    Clears the selected prompt ID and File Search Stores system-instruction text
		    without modifying any prompt record in the database.
		
		Returns:
		    None: This function updates Streamlit session state through side effects.
		"""
		try:
			clear_prompt_state( prompt_id_key='stores_prompt_id',
				instruction_key='stores_system_instructions' )
		
		except Exception as e:
			exception = Error( e )
			exception.module = 'app'
			exception.cause = 'clear_stores_prompt'
			exception.method = 'clear_stores_prompt( ) -> None'
			Logger( ).write( exception )
			raise exception
	
	def convert_stores_prompt( ) -> None:
		"""Convert the File Search Stores prompt.
		
		Purpose:
		    Converts the File Search Stores system instructions between supported XML prompt
		    blocks and Markdown headings.
		
		Returns:
		    None: This function updates Streamlit session state through side effects.
		"""
		try:
			convert_prompt_state( instruction_key='stores_system_instructions' )
		
		except Exception as e:
			exception = Error( e )
			exception.module = 'app'
			exception.cause = 'convert_stores_prompt'
			exception.method = 'convert_stores_prompt( ) -> None'
			Logger( ).write( exception )
			raise exception
	
	def run_file_search_store_query( prompt: str, store_name: str ) -> str:
		"""Run a File Search Stores query.
	
		Purpose:
			Sends a user prompt through the Gemini Interactions API and enables File Search
			grounding against the selected File Search Store. The function resolves the active
			model and inference settings, excludes the current user message from prior history,
			updates token counters, and returns normalized response text.
	
		Args:
			prompt (str): User question submitted through the File Search Stores chat input.
			store_name (str): Selected File Search Store resource name.
	
		Returns:
			str: Generated answer grounded in the selected File Search Store.
	
		Raises:
			Error: Raised when validation, Gemini execution, response normalization, or usage
				accounting fails.
			ValueError: Raised when ``prompt``, ``store_name``, or the selected model is missing.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'store_name', store_name )
			prompt_text = str( prompt ).strip( )
			selected_store = str( store_name ).strip( )
			selected_model = str( st.session_state.get( 'stores_model', '' ) or '' ).strip( )
			throw_if( 'prompt_text', prompt_text )
			throw_if( 'selected_store', selected_store )
			throw_if( 'selected_model', selected_model )
			context = st.session_state.get( 'stores_input', [ ] )
			if not isinstance( context, list ):
				context = [ ]
			
			if not context:
				context = st.session_state.get( 'stores_messages', [ ] )
				if not isinstance( context, list ):
					context = [ ]
				
				if context:
					context = context[ :-1 ]
			
			max_tokens = int( st.session_state.get( 'stores_max_tokens', 0 ) )
			system_instructions = str(
				st.session_state.get( 'stores_system_instructions', '', ) or '' ).strip( )
			response_format = str(
				st.session_state.get( 'stores_response_format', '', ) or '' ).strip( )
			reasoning = str( st.session_state.get( 'stores_reasoning', '', ) or '' ).strip( )
			tool_choice = str( st.session_state.get( 'stores_tool_choice', '', ) or '' ).strip( )
			
			stream = bool( st.session_state.get( 'stores_stream', False ) )
			response = chat.generate_text( prompt=prompt_text, model=selected_model, number=1,
				top_k=0, frequency=0,
				presence=0, max_tokens=max_tokens, stops=[ ],
				instruct=system_instructions, response_format=response_format,
				tools=[ 'file_search' ], tool_choice=tool_choice or None, reasoning=reasoning,
				modalities=[ 'text' ], media_resolution='', context=context, content='', urls=[ ],
				max_urls=0, response_schema='', safety_profile='',
				file_search_store_names=[ selected_store ], stream=stream,
				stream_handler=on_stream_chunk if stream else None, )
			
			if response is None:
				raise ValueError( 'Gemini returned no File Search response.' )
			
			response_text = str( response ).strip( )
			if not response_text:
				raise ValueError( 'Gemini returned an empty File Search response.' )
			
			structured_history = chat.get_structured_history( )
			st.session_state[ 'stores_input' ] = (
				structured_history if structured_history else [ ])
			update_counters( chat.response )
			return response_text
		except Exception as e:
			exception = Error( e )
			exception.module = 'app'
			exception.cause = 'run_file_search_store_query'
			exception.method = 'run_file_search_store_query( prompt: str, store_name: str ) -> str'
			Logger( ).write( exception )
			raise exception
	
	if st.session_state.get( 'clear_instructions' ):
		st.session_state[ 'stores_system_instructions' ] = ''
		st.session_state[ 'stores_prompt_id' ] = None
		st.session_state[ 'clear_instructions' ] = False
	
	left, center, right = st.columns( [ 0.025, 0.950, 0.025 ] )
	with center:
		st.subheader( '📦 File Search Stores', help=cfg.VECTORSTORES_API )
		
		st.divider( )
		
		# ------------------------------------------------------------------
		# Expander — Mind Controls
		# ------------------------------------------------------------------
		with st.expander( label='Mind Controls', icon='🧠', expanded=False, width='stretch' ):
			
			# --------- LLM Settings ---------
			with st.expander( label='LLM Settings', icon='🧊', expanded=False, width='stretch' ):
				model_c1, model_c2, model_c3 = st.columns( [ 0.40, 0.35, 0.25 ], border=True,
					gap='xxsmall' )
				
				# ------- Model ------
				with model_c1:
					stores_model = st.selectbox( label='Model', options=list( chat.model_options ),
						key='stores_model', index=None, placeholder='Options',
						help=('REQUIRED. Gemini model used to answer questions '
						      'against the selected File Search Store.') )
				
				# ----- -----
				with model_c2:
					chat.model = stores_model or chat.model
					stores_reasoning = st.selectbox( label='Thinking Level',
						options=list( chat.reasoning_options ), key='stores_reasoning', index=None,
						placeholder='Options', help=cfg.REASONING )

				# ----- -----
				with model_c3:
					stores_number = st.slider( label='Candidates', min_value=1, max_value=8,
						value=max( 1, int( st.session_state.get( 'stores_number', 1 ) or 1 ) ),
						step=1, disabled=True, key='stores_number',
						help=('Maximum number of candidate responses requested '
						      'from the model.') )
				
				st.button( label='Reset', key='stores_model_reset', icon='🔄', width='stretch',
					on_click=reset_stores_model_settings )
			
			# --------- Inference Settings ---------
			with st.expander( label='Inference Settings', icon='🎚️', expanded=False,
					width='stretch' ):
				inference_c1, inference_c2, inference_c3, inference_c4 = (
					st.columns( [ 0.25, 0.25, 0.25, 0.25 ], border=True, gap='xxsmall' ))

				# ----- -----
				with inference_c1:
					stores_temperature = st.slider( disabled=True, label='Temperature', min_value=-2.0,
						max_value=2.0, step=0.01, key='stores_temperature', help=cfg.TEMPERATURE )

				# ----- -----
				with inference_c2:
					stores_top_percent = st.slider( disabled=True, label='Top-P', min_value=0.0, max_value=1.0,
						step=0.01, key='stores_top_percent', help=cfg.TOP_P )

				# ----- -----
				with inference_c3:
					stores_frequency = st.slider( label='Frequency Penalty', min_value=-2.0,
						max_value=2.0, step=0.01, disabled=True, key='stores_frequency_penalty',
						help=cfg.FREQUENCY_PENALTY )

				# ----- -----
				with inference_c4:
					stores_presence = st.slider( label='Presence Penalty', min_value=-2.0,
						max_value=2.0, step=0.01, disabled=True, key='stores_presence_penalty',
						help=cfg.PRESENCE_PENALTY )
				
				st.button( label='Reset', key='stores_inference_reset', icon='🔄', width='stretch',
					on_click=reset_stores_inference_settings )
			
			# --------- Response Settings ---------
			with st.expander( label='Response Settings', icon='↔️', expanded=False,
					width='stretch' ):
				response_c1, response_c2, response_c3 = st.columns( [ 0.40, 0.35, 0.25 ],
					border=True, gap='xxsmall' )

				# ----- -----
				with response_c1:
					stores_max_tokens = st.slider( label='Max Output Tokens', min_value=0,
						max_value=100000, step=500, key='stores_max_tokens',
						help=cfg.MAX_OUTPUT_TOKENS )

				# ----- -----
				with response_c2:
					stores_format = st.selectbox( label='Response Format',
						options=list( chat.format_options ), key='stores_response_format',
						index=None, placeholder='Options',
						help='Optional Gemini response MIME type.' )

				# ----- -----
				with response_c3:
					stores_stream = st.toggle( label='Stream', key='stores_stream',
						help=cfg.STREAM )
				
				st.button( label='Reset', key='stores_response_reset', icon='🔄', width='stretch',
					on_click=reset_stores_response_settings )
		
		# ------------------------------------------------------------------
		# Expander — System Instructions
		# ------------------------------------------------------------------
		render_system_prompt_expander( state_prefix='stores',
			allowed_categories=FILESEARCHSTORE_PROMPT_CATEGORIES,
			instruction_key='stores_system_instructions', label='System Instructions', height=135 )
		
		st.markdown( cfg.BLUE_DIVIDER, unsafe_allow_html=True )
		st.caption( 'File Search Store Management' )
		
		stores_left, stores_right = st.columns( [ 0.50, 0.50 ], border=True )
		with stores_left:
			# ------------------------------------------------------------------
			# Expander — Create File Search Stores
			# ------------------------------------------------------------------
			with st.expander( label='Create', expanded=True ):
				new_store_name = st.text_input( label='New File Search Store name',
					key='stores_new_store_name' )
				
				if st.button( label='Create', icon='➕', key='stores_create_store',
						width='stretch' ):
					if not str( new_store_name or '' ).strip( ):
						st.warning( 'Enter a File Search Store Name.' )
					else:
						try:
							result = searcher.create( str( new_store_name ).strip( ) )
							created_name = result.name
							st.success( f'Created File Search Store: {created_name}' )
						except Exception as e:
							exception = Error( e )
							exception.module = 'app'
							exception.cause = 'File Search Store creation'
							exception.method = ('searcher.create( new_store_name )')
							Logger( ).write( exception )
							st.error( f'Create store failed: {exception.info}' )
			
			try:
				store_map = searcher.refresh_collections( )
			except Error as exception:
				store_map = { }
				st.error( f'Unable to list stores: {exception.info}' )
			store_options: List[ Tuple[ str, str ] ] = [ ]
			if isinstance( store_map, dict ):
				store_options = [ (str( name ), str( identifier )) for name, identifier in
					store_map.items( ) if str( identifier or '' ).strip( ) ]
			
			store_lookup = { identifier: name for name, identifier in store_options }
			store_ids = list( store_lookup.keys( ) )
			
			# ------------------------------------------------------------------
			# Expander — Retrieve File Search Stores
			# ------------------------------------------------------------------
			with st.expander( label='Retrieve', expanded=True ):
				if store_ids:
					selected_store_id = st.selectbox( label='Select File Search Store',
						options=store_ids, format_func=lambda identifier: (
							f'{store_lookup.get( identifier, identifier )} '
							f'— {identifier}'), index=(store_ids.index(
							st.session_state.get( 'stores_id' ) ) if st.session_state.get(
							'stores_id' ) in store_ids else None), key='stores_store_selector',
						placeholder='Options' )
					
					# ----- -----
					if selected_store_id:
						st.session_state[ 'stores_id' ] = (selected_store_id)
						st.session_state[ 'stores_selected_label' ] = (
							store_lookup.get( selected_store_id, selected_store_id ))
					
					store_action_c1, store_action_c2 = st.columns( [ 0.50, 0.50 ] )
					with store_action_c1:
						if st.button( label='File Search Store', icon='📥',
								key='retrieve_filestore',
								width='stretch' ):
							active_store_id = str(
								st.session_state.get( 'stores_id', '' ) or '' ).strip( )
							
							if not active_store_id:
								st.warning( 'No File Search Store Selected.' )
							else:
								try:
									store_result = searcher.retrieve( store_id=active_store_id )
									st.write( 'Name:', store_result.name )
									st.write( 'Files:', store_result.active_documents_count or 0 )
									usage_bytes = store_result.size_bytes or 0
									st.write( 'Size (MB):',
										round( float( usage_bytes or 0 ) / 1_048_576, 2 ) )
								
								except Exception as e:
									exception = Error( e )
									exception.module = 'app'
									exception.cause = ('File Search Store retrieval')
									exception.method = 'searcher.retrieve( "store_id: str )")'
									Logger( ).write( exception )
									st.error( "retrieve() failed: f{exception.info}" )
					
					with store_action_c2:
						if st.button( label='Delete File Search Store',
										icon='❌', key='delete_store', width='stretch' ):
							active_store_id = str(
								st.session_state.get( 'stores_id', '' ) or '' ).strip( )
							
							if not active_store_id:
								st.warning( 'No File Search Store Selected.' )
							else:
								try:
									searcher.delete( store_id=active_store_id )
									st.session_state[ 'stores_id' ] = ''
									st.session_state[ 'stores_selected_label' ] = ''
									st.success( 'File Search Store deleted.' )
									st.rerun( )
								
								except Exception as e:
									exception = Error( e )
									exception.module = 'app'
									exception.cause = ('File Search Store deletion')
									exception.method = 'searcher.delete( store_id: str )'
									Logger( ).write( exception )
									st.error( f'Delete failed: f{exception.info}' )
				
				else:
					st.info( 'No File Search Stores are currently available.' )
		
		# ------------------------------------------------------------------
		# File Uploader
		# ------------------------------------------------------------------
		with stores_right:
			st.caption( 'Upload File' )
			uploaded_file = st.file_uploader( label='Upload file (index in selected store)',
				type=[ 'pdf', 'txt', 'md', 'docx', 'png', 'jpg', 'jpeg', ],
				key='stores_file_uploader' )
			if uploaded_file is not None:
				active_store_id = st.session_state.get( 'stores_id' )
				if active_store_id not in store_lookup:
					st.warning( 'Select a File Search Store first.' )
				elif not uploaded_file.size:
					st.warning( 'The uploaded file could not be prepared.' )
				
				else:
					if st.button( label='Upload File', icon='📤', key='stores_upload_file',
							width='stretch' ):
						with st.spinner( 'Indexing the selected document…' ):
							try:
								tmp_path = save_temp( uploaded_file )
								try:
									file_identifier = searcher.upload( tmp_path, active_store_id, uploaded_file.name )
								finally:
									if tmp_path:
										Path( tmp_path ).unlink( missing_ok=True )
								st.success( f'Indexed document: {file_identifier}' )
							except Exception as e:
								exception = Error( e )
								exception.module = 'app'
								exception.cause = ('File Search Store file upload')
								exception.method = ('FileSearch upload method')
								Logger( ).write( exception )
								st.error( f'Upload failed: {exception.info}' )
			
			active_store_label = str(
				st.session_state.get( 'stores_selected_label', '' ) or '' ).strip( )
			active_store_id = str( st.session_state.get( 'stores_id', '' ) or '' ).strip( )
			if active_store_id:
				st.info( f'Active File Search Store: {active_store_label or active_store_id}' )
			else:
				st.info( 'Select a File Search Store to enable grounded chat.' )
		
		st.markdown( cfg.BLUE_DIVIDER, unsafe_allow_html=True )
		
		for message in st.session_state.get( 'stores_messages', [ ] ):
			if not isinstance( message, dict ):
				continue
			
			message_role = str( message.get( 'role', 'assistant' ) or 'assistant' ).strip( )
			message_content = str( message.get( 'content', '' ) or '' ).strip( )
			if not message_content:
				continue
			
			message_avatar = (cfg.JENI if message_role == 'assistant' else None)
			with st.chat_message( message_role, avatar=message_avatar ):
				st.markdown( message_content )
		
		# ------------------------------------------------------------------
		# File Search Stores Chat Input
		# ------------------------------------------------------------------
		stores_prompt = st.chat_input( 'Ask a question about the selected File Search Store …',
			key='stores_chat_input', disabled=not active_store_id or not stores_model )
		
		if (stores_prompt is not None and str( stores_prompt ).strip( )):
			stores_prompt = str( stores_prompt ).strip( )
			active_store_id = str( st.session_state.get( 'stores_id', '' ) or '' ).strip( )
			st.session_state[ 'stores_messages' ].append( { 'role': 'user',
				'content': stores_prompt, } )
			
			with st.chat_message( 'assistant', avatar=cfg.JENI ):
				with st.spinner( 'Searching the selected File Search Store…' ):
					try:
						stream_buffer = [ ]
						stream_placeholder = st.empty( )
						response_text = run_file_search_store_query( prompt=stores_prompt,
							store_name=active_store_id, )
						
						stream_placeholder.markdown( response_text )
						grounding_sources = chat.get_grounding_sources( )
						if grounding_sources:
							st.session_state[ 'last_sources' ] = grounding_sources
							with st.expander( label='File Search Sources', icon='🔎',
									expanded=False,
									width='stretch', ):
								for source in grounding_sources:
									source_title = str( source.get( 'title' ) or source.get(
										'files_id' ) or source.get(
										'url' ) or 'File Search Result' ).strip( )
									source_url = str( source.get( 'url' ) or '' ).strip( )
									source_snippet = str( source.get( 'snippet' ) or '' ).strip( )
									if source_url:
										st.markdown( f'- [{source_title}]({source_url})' )
									else:
										st.markdown( f'- {source_title}' )
									
									if source_snippet:
										st.caption( source_snippet )
						else:
							st.session_state[ 'last_sources' ] = [ ]
						
						st.session_state[ 'stores_messages' ].append( { 'role': 'assistant',
							'content': response_text, } )
						
						
						st.session_state[ 'last_answer' ] = response_text
					except Exception as e:
						exception = (e if isinstance( e, Error ) else Error( e ))
						st.error( f'File Search query failed: {exception.info}' )
		
		# ------  Clear Messages ---------
		st.button( label='Clear Messages', key='stores_clear_messages', icon='🧹', width='content',
			on_click=clear_stores_messages )

# ======================================================================================
# CLOUD BUCKET MODE
# ======================================================================================
elif mode == 'Google Cloud Buckets':
	bucket_model = st.session_state.get( 'bucket_model', '' )
	bucket_format = st.session_state.get( 'bucket_response_format', '' )
	bucket_top_percent = st.session_state.get( 'bucket_top_percent', 0.0 )
	bucket_frequency = st.session_state.get( 'bucket_frequency_penalty', 0.0 )
	bucket_presence = st.session_state.get( 'bucket_presence_penalty', 0.0 )
	bucket_number = st.session_state.get( 'bucket_number', 1 )
	bucket_temperature = st.session_state.get( 'bucket_temperature', 0.0 )
	bucket_stream = st.session_state.get( 'bucket_stream', False )
	bucket_store = st.session_state.get( 'bucket_store', False )
	bucket_input = st.session_state.get( 'bucket_input', [ ] )
	bucket_reasoning = st.session_state.get( 'bucket_reasoning', '' )
	bucket_tool_choice = st.session_state.get( 'bucket_tool_choice', '' )
	bucket_messages = st.session_state.get( 'bucket_messages', [ ] )
	bucket_background = st.session_state.get( 'bucket_background', False )
	bucket_max_tokens = st.session_state.get( 'bucket_max_tokens', 0 )
	bucket_id = st.session_state.get( 'bucket_id', '' )
	bucket_system_instructions = st.session_state.get( 'bucket_system_instructions', '' )
	searcher = CloudBuckets( )
	chat = Chat( )
	
	# -------- Session-State Guards --------
	if not isinstance( st.session_state.get( 'bucket_messages' ), list ):
		st.session_state[ 'bucket_messages' ] = [ ]
	
	if not isinstance( st.session_state.get( 'bucket_input' ), list ):
		st.session_state[ 'bucket_input' ] = [ ]
	
	if 'bucket_prompt_id' not in st.session_state:
		st.session_state[ 'bucket_prompt_id' ] = None
	
	if 'bucket_selected_label' not in st.session_state:
		st.session_state[ 'bucket_selected_label' ] = ''
	
	# ----- Callbacks --------
	def reset_bucket_model_settings( ) -> None:
		"""Reset Google Cloud Buckets model settings.
		
		Purpose:
		    Removes the model, reasoning, and candidate controls so Streamlit restores
		    their initial values during the subsequent rerun.
		
		Returns:
		    None: This function updates Streamlit session state through side effects.
		"""
		try:
			for key in [ 'bucket_model', 'bucket_reasoning', 'bucket_number' ]:
				st.session_state.pop( key, None )
		
		except Exception as e:
			exception = Error( e )
			exception.module = 'app'
			exception.cause = 'reset_bucket_model_settings'
			exception.method = 'reset_bucket_model_settings( ) -> None'
			Logger( ).write( exception )
			raise exception
	
	def reset_bucket_inference_settings( ) -> None:
		"""Reset Google Cloud Buckets inference settings.
		
		Purpose:
		    Removes the sampling and penalty controls so Streamlit restores their initial
		    values during the subsequent rerun.
		
		Returns:
		    None: This function updates Streamlit session state through side effects.
		"""
		try:
			for key in [ 'bucket_temperature', 'bucket_top_percent', 'bucket_frequency_penalty',
				'bucket_presence_penalty' ]:
				st.session_state.pop( key, None )
		
		except Exception as e:
			exception = Error( e )
			exception.module = 'app'
			exception.cause = 'reset_bucket_inference_settings'
			exception.method = 'reset_bucket_inference_settings( ) -> None'
			Logger( ).write( exception )
			raise exception
	
	def reset_bucket_response_settings( ) -> None:
		"""Reset Google Cloud Buckets response settings.
		
		Purpose:
		    Removes the output-token, response-format, and streaming controls so Streamlit
		    restores their initial values during the subsequent rerun.
		
		Returns:
		    None: This function updates Streamlit session state through side effects.
		"""
		try:
			for key in [ 'bucket_max_tokens', 'bucket_response_format', 'bucket_stream' ]:
				st.session_state.pop( key, None )
		
		except Exception as e:
			exception = Error( e )
			exception.module = 'app'
			exception.cause = 'reset_bucket_response_settings'
			exception.method = 'reset_bucket_response_settings( ) -> None'
			Logger( ).write( exception )
			raise exception
	
	def clear_bucket_messages( ) -> None:
		"""Clear Google Cloud Buckets conversation history.
		
		Purpose:
		    Removes user and assistant messages while preserving the selected bucket,
		    uploaded files, model controls, and system instructions.
		
		Returns:
		    None: This function updates Streamlit session state through side effects.
		"""
		try:
			st.session_state[ 'bucket_messages' ] = [ ]
			st.session_state[ 'bucket_input' ] = [ ]
			st.session_state[ 'last_answer' ] = ''
			st.session_state[ 'last_sources' ] = [ ]
		
		except Exception as e:
			exception = Error( e )
			exception.module = 'app'
			exception.cause = 'clear_bucket_messages'
			exception.method = 'clear_bucket_messages( ) -> None'
			Logger( ).write( exception )
			raise exception
	
	def on_bucket_prompt_change( ) -> None:
		"""Load the selected Google Cloud Buckets prompt.
		
		Purpose:
		    Retrieves the selected prompt by its stable database ID and copies its Text
		    value into the mode-specific system-instruction control.
		
		Returns:
		    None: This function updates Streamlit session state through side effects.
		"""
		try:
			load_prompt_into_state( prompt_id_key='bucket_prompt_id',
				instruction_key='bucket_system_instructions' )
		
		except Exception as e:
			exception = Error( e )
			exception.module = 'app'
			exception.cause = 'on_bucket_prompt_change'
			exception.method = 'on_bucket_prompt_change( ) -> None'
			Logger( ).write( exception )
			raise exception
	
	def clear_bucket_prompt( ) -> None:
		"""Clear the Google Cloud Buckets prompt.
		
		Purpose:
		    Clears the selected prompt ID and system-instruction text without modifying
		    any prompt record in the database.
		
		Returns:
		    None: This function updates Streamlit session state through side effects.
		"""
		try:
			clear_prompt_state( prompt_id_key='bucket_prompt_id',
				instruction_key='bucket_system_instructions' )
		
		except Exception as e:
			exception = Error( e )
			exception.module = 'app'
			exception.cause = 'clear_bucket_prompt'
			exception.method = 'clear_bucket_prompt( ) -> None'
			Logger( ).write( exception )
			raise exception
	
	def convert_bucket_prompt( ) -> None:
		"""Convert the Google Cloud Buckets prompt.
		
		Purpose:
		    Converts the system instructions between supported XML prompt blocks and
		    Markdown headings.
		
		Returns:
		    None: This function updates Streamlit session state through side effects.
		"""
		try:
			convert_prompt_state( instruction_key='bucket_system_instructions' )
		
		except Exception as e:
			exception = Error( e )
			exception.module = 'app'
			exception.cause = 'convert_bucket_prompt'
			exception.method = 'convert_bucket_prompt( ) -> None'
			Logger( ).write( exception )
			raise exception
	
	def run_bucket_chat_query( prompt: str, selected_bucket_id: str, selected_bucket_label: str ) -> str:
		"""Run a Google Cloud Buckets chat query.
	
		Purpose:
			Builds an operational context describing the selected Google Cloud Storage bucket,
			submits the user request through the Gemini Interactions wrapper, updates token usage,
			and returns normalized response text. The bucket identifier and label provide contextual
			metadata only; this function does not retrieve or inspect bucket objects.
	
		Args:
			prompt (str): User request submitted through the Google Cloud Buckets chat input.
			selected_bucket_id (str): Selected Google Cloud Storage bucket identifier.
			selected_bucket_label (str): Display label associated with the selected bucket.
	
		Returns:
			str: Generated response based on the user request and bucket metadata.
	
		Raises:
			Error: Raised when validation, Gemini execution, response normalization, or usage
				accounting fails.
			ValueError: Raised when ``prompt`` or the selected model is missing.
		"""
		try:
			throw_if( 'prompt', prompt )
			
			prompt_text = str( prompt ).strip( )
			active_bucket_id = str( selected_bucket_id or '' ).strip( )
			active_bucket_label = str( selected_bucket_label or '' ).strip( )
			selected_model = str( st.session_state.get( 'bucket_model', '' ) or '' ).strip( )
			throw_if( 'prompt_text', prompt_text )
			throw_if( 'selected_model', selected_model )
			context = st.session_state.get( 'bucket_input', [ ] )
			if not isinstance( context, list ):
				context = [ ]
			
			if not context:
				context = st.session_state.get( 'bucket_messages', [ ], )
				
				if not isinstance( context, list ):
					context = [ ]
				
				if context:
					context = context[ :-1 ]
			
			bucket_context = ('Google Cloud Storage operational context:\n'
			                  f'Bucket Name: '
			                  f'{active_bucket_label or "Not selected"}\n'
			                  f'Bucket ID: '
			                  f'{active_bucket_id or "Not selected"}\n\n'
			                  'The bucket name and identifier are contextual metadata only. '
			                  'Do not state or imply that bucket objects, object contents, '
			                  'metadata, permissions, or storage configuration were inspected '
			                  'unless those values are explicitly supplied in the user request.')
			
			system_instructions = str(
				st.session_state.get( 'bucket_system_instructions', '', ) or '' ).strip( )
			
			combined_instructions = '\n\n'.join(
				part for part in [ system_instructions, bucket_context, ] if part )
			
			max_tokens = int( st.session_state.get( 'bucket_max_tokens', 0, ) )
			response_format = str(
				st.session_state.get( 'bucket_response_format', '', ) or '' ).strip( )
			reasoning = str( st.session_state.get( 'bucket_reasoning', '', ) or '' ).strip( )
			tool_choice = str( st.session_state.get( 'bucket_tool_choice', '', ) or '' ).strip( )
			stream = bool( st.session_state.get( 'bucket_stream', False, ) )
			response = chat.generate_text( prompt=prompt_text, model=selected_model, number=1,
				top_k=0, frequency=0,
				presence=0, max_tokens=max_tokens, stops=[ ],
				instruct=combined_instructions, response_format=response_format, tools=[ ],
				tool_choice=tool_choice or None, reasoning=reasoning, modalities=[ 'text' ],
				media_resolution='', context=context, content='', urls=[ ], max_urls=0,
				response_schema='', safety_profile='', file_search_store_names=[ ], stream=stream,
				stream_handler=on_stream_chunk if stream else None )
			
			if response is None:
				raise ValueError( 'Gemini returned no Google Cloud Buckets response.' )
			
			response_text = str( response ).strip( )
			if not response_text:
				raise ValueError( 'Gemini returned an empty Google Cloud Buckets response.' )
	
			st.session_state[ 'bucket_input' ] = chat.get_structured_history( )
			update_counters( chat.response )
			return response_text
		except Exception as e:
			exception = Error( e )
			exception.module = 'app'
			exception.cause = 'run_bucket_chat_query'
			exception.method = 'run_bucket_chat_query( prompt: str, selected_bucket_id: str, selected_bucket_label: str ) -> str'
			Logger( ).write( exception )
			raise exception
	
	if st.session_state.get( 'clear_instructions' ):
		st.session_state[ 'bucket_system_instructions' ] = ''
		st.session_state[ 'bucket_prompt_id' ] = None
		st.session_state[ 'clear_instructions' ] = False
	
	left, center, right = st.columns( [ 0.025, 0.950, 0.025 ] )
	with center:
		st.subheader( '🧊 Google Cloud Buckets', help=cfg.VECTORSTORES_API )
		
		st.divider( )
		
		# ------------------------------------------------------------------
		# Expander - Mind Controls
		# ------------------------------------------------------------------
		with st.expander( label='Mind Controls', icon='🧠', expanded=False, width='stretch' ):
			
			# ------ LLM Settings ---------
			with st.expander( label='LLM Settings', icon='🧊', expanded=False, width='stretch' ):
				model_c1, model_c2, model_c3 = st.columns( [ 0.40, 0.35, 0.25 ], border=True,
					gap='xxsmall' )

				# ----- -----
				with model_c1:
					bucket_model = st.selectbox( label='Model', options=list( chat.model_options ),
						key='bucket_model', index=None, placeholder='Options',
						help=('REQUIRED. Gemini model used by the Google Cloud '
						      'Buckets conversational assistant.') )

				# ----- -----
				with model_c2:
					chat.model = bucket_model or chat.model
					bucket_reasoning = st.selectbox( label='Thinking Level',
						options=list( chat.reasoning_options ), key='bucket_reasoning', index=None,
						placeholder='Options', help=cfg.REASONING )

				# ----- -----
				with model_c3:
					bucket_number = st.slider( label='Candidates', min_value=1, max_value=8,
						value=max( 1, int( st.session_state.get( 'bucket_number', 1 ) or 1 ) ),
						step=1, disabled=True, key='bucket_number', help='Maximum number of candidate '
						                                  'responses.' )
				
				st.button( label='Reset', key='bucket_model_reset', icon='🔄', width='stretch',
					on_click=reset_bucket_model_settings )
			
			# ------ Inference Settings ---------
			with st.expander( label='Inference Settings', icon='🎚️', expanded=False,
					width='stretch' ):
				inference_c1, inference_c2, inference_c3, inference_c4 = (
					st.columns( [ 0.25, 0.25, 0.25, 0.25 ], border=True, gap='xxsmall' ))

				# ----- -----
				with inference_c1:
					bucket_temperature = st.slider( disabled=True, label='Temperature', min_value=-2.0,
						max_value=2.0, step=0.01, key='bucket_temperature', help=cfg.TEMPERATURE )

				# ----- -----
				with inference_c2:
					bucket_top_percent = st.slider( disabled=True, label='Top-P', min_value=0.0, max_value=1.0,
						step=0.01, key='bucket_top_percent', help=cfg.TOP_P )

				# ----- -----
				with inference_c3:
					bucket_frequency = st.slider( label='Frequency Penalty', min_value=-2.0,
						max_value=2.0, step=0.01, disabled=True, key='bucket_frequency_penalty',
						help=cfg.FREQUENCY_PENALTY )

				# ----- -----
				with inference_c4:
					bucket_presence = st.slider( label='Presence Penalty', min_value=-2.0,
						max_value=2.0, step=0.01, disabled=True, key='bucket_presence_penalty',
						help=cfg.PRESENCE_PENALTY )
				
				st.button( label='Reset', key='bucket_inference_reset', icon='🔄', width='stretch',
					on_click=reset_bucket_inference_settings )
			
			# ------ Response Settings ---------
			with st.expander( label='Response Settings', icon='↔️', expanded=False,
					width='stretch' ):
				response_c1, response_c2, response_c3 = st.columns( [ 0.40, 0.35, 0.25 ],
					border=True, gap='xxsmall' )

				# ----- -----
				with response_c1:
					bucket_max_tokens = st.slider( label='Max Output Tokens', min_value=0,
						max_value=100000, step=500, key='bucket_max_tokens',
						help=cfg.MAX_OUTPUT_TOKENS )

				# ----- -----
				with response_c2:
					bucket_format = st.selectbox( label='Response Format',
						options=list( chat.format_options ), key='bucket_response_format',
						index=None, placeholder='Options',
						help='Optional Gemini response MIME type.' )

				# ----- -----
				with response_c3:
					bucket_stream = st.toggle( label='Stream', key='bucket_stream',
						help=cfg.STREAM )
				
				st.button( label='Reset', key='bucket_response_reset', icon='🔄', width='stretch',
					on_click=reset_bucket_response_settings )
		
		# ------------------------------------------------------------------
		# Expander — System Instructions
		# ------------------------------------------------------------------
		render_system_prompt_expander( state_prefix='bucket',
			allowed_categories=CLOUDBUCKET_PROMPT_CATEGORIES,
			instruction_key='bucket_system_instructions', label='System Instructions', height=135 )
		
		st.divider( )
		st.caption( 'Cloud Bucket Management' )
		
		buckets_left, buckets_right = st.columns( [ 0.50, 0.50 ], border=True )
		with buckets_left:
			# ----------------------------------------------------------
			# Expander — Create Bucket
			# ----------------------------------------------------------
			with st.expander( label='Create', expanded=False ):
				new_bucket_name = st.text_input( label='New Cloud Bucket name',
					key='bucket_new_name' )
				
				if st.button( label='Create', icon='➕', key='bucket_create', width='stretch' ):
					if not str( new_bucket_name or '' ).strip( ):
						st.warning( 'Enter a Cloud Bucket Name.' )
					else:
						try:
							result = searcher.create_bucket( bucket=new_bucket_name )
							created_name = result.name
							
							st.success( f'Created Cloud Bucket: {created_name}' )
						
						except Exception as e:
							exception = Error( e )
							exception.module = 'app'
							exception.cause = 'Cloud Bucket creation'
							exception.method = ('searcher.create_bucket( bucket: str )')
							Logger( ).write( exception )
							st.error( f'Create bucket failed: {exception.info}' )
			
			# ----------------------------------------------------------
			# Container - Retrieve and Delete Bucket
			# ----------------------------------------------------------
			bucket_map = searcher.collections.copy( )
			try:
				for bucket_name in searcher.list_buckets( ):
					bucket_map[ bucket_name ] = bucket_name
			except Error as exception:
				st.warning( f'Unable to list project buckets: {exception.info}' )
			bucket_options: List[ Tuple[ str, str ] ] = [ ]
			if isinstance( bucket_map, dict ):
				bucket_options = [ (str( name ), str( identifier )) for name, identifier in
					bucket_map.items( ) if str( identifier or '' ).strip( ) ]
			
			bucket_lookup = { identifier: name for name, identifier in bucket_options }
			bucket_ids = list( bucket_lookup.keys( ) )
			
			# ----------------------------------------------------------
			# Expander — Retrieve Bucket
			# ----------------------------------------------------------
			with st.expander( label='Retrieve', expanded=True ):
				if bucket_ids:
					selected_bucket_id = st.selectbox( label='Select Cloud Bucket',
						options=bucket_ids, format_func=lambda identifier: (
							f'{bucket_lookup.get( identifier, identifier )} '
							f'— {identifier}'), index=(bucket_ids.index(
							st.session_state.get( 'bucket_id' ) ) if st.session_state.get(
							'bucket_id' ) in bucket_ids else None), key='bucket_selector',
						placeholder='Options' )
					
					if selected_bucket_id:
						st.session_state[ 'bucket_id' ] = (selected_bucket_id)
						st.session_state[ 'bucket_selected_label' ] = bucket_lookup.get(
							selected_bucket_id, selected_bucket_id )
					
					action_c1, action_c2 = st.columns( [ 0.50, 0.50 ] )
					with action_c1:
						if st.button( label='Cloud Bucket', icon='📥', key='bucket_retrieve',
								width='stretch' ):
							active_bucket_id = str(
								st.session_state.get( 'bucket_id', '' ) or '' ).strip( )
							
							if not active_bucket_id:
								st.warning( 'No Cloud Bucket Selected.' )
							else:
								try:
									bucket_result = searcher.retrieve_bucket(
										active_bucket_id.partition( '/' )[ 0 ] )
									
									st.write( 'Name:', bucket_result.name )
									st.write( 'Location:', bucket_result.location )
									st.write( 'Storage Class:', bucket_result.storage_class )
								except Exception as e:
									exception = Error( e )
									exception.module = 'app'
									exception.cause = ('Cloud Bucket retrieval')
									exception.method = 'searcher.retrieve( bucket: str )'
									Logger( ).write( exception )
									st.error( "retrieve() failed: f'{exception.info}'" )
					
					with action_c2:
						if st.button( label='Delete Cloud Bucket', icon='❌', key='bucket_delete',
								disabled='/' in (st.session_state.get( 'bucket_id' ) or ''), width='stretch' ):
							active_bucket_id = str(
								st.session_state.get( 'bucket_id', '' ) or '' ).strip( )
							
							if not active_bucket_id:
								st.warning( 'No Cloud Bucket Selected.' )
							else:
								try:
									searcher.delete_bucket( active_bucket_id )
									st.session_state[ 'bucket_id' ] = ''
									st.session_state[ 'bucket_selected_label' ] = ''
									st.success( 'Cloud Bucket deleted.' )
									st.rerun( )
								
								except Exception as e:
									exception = Error( e )
									exception.module = 'app'
									exception.cause = ('Cloud Bucket deletion')
									exception.method = 'searcher.delete_bucket( bucket: str )'
									Logger( ).write( exception )
									st.error( f'Delete failed: {exception.info}' )
				
				else:
					st.info( 'No Cloud Buckets are currently available.' )
		
		# ------------------------------------------------------------------
		#  File Upload
		# ------------------------------------------------------------------
		with buckets_right:
			st.caption( 'Upload File' )
			uploaded_file = st.file_uploader( label='Upload file',
				type=[ 'pdf', 'txt', 'md', 'docx', 'png', 'jpg', 'jpeg', ],
				key='bucket_file_uploader' )
			
			if uploaded_file is not None:
				active_bucket_id = st.session_state.get( 'bucket_id' )
				if active_bucket_id not in bucket_lookup:
					st.warning( 'Select a Cloud Bucket first.' )
				elif not uploaded_file.size:
					st.warning( 'The uploaded file could not be prepared.' )
				
				else:
					if st.button( label='Upload File', icon='📤', key='bucket_upload',
							width='stretch' ):
						with st.spinner( 'Uploading to Google Cloud Storage…' ):
							try:
								bucket_name, separator, prefix = active_bucket_id.partition( '/' )
								object_name = prefix + separator + Path( uploaded_file.name ).name
								tmp_path = save_temp( uploaded_file )
								try:
									file_identifier = searcher.upload( tmp_path, bucket_name, object_name ).name
								finally:
									if tmp_path:
										Path( tmp_path ).unlink( missing_ok=True )
								st.success( f'Uploaded file: {file_identifier}' )
							
							except Exception as e:
								exception = Error( e )
								exception.module = 'app'
								exception.cause = 'Cloud Bucket upload'
								exception.method = ('CloudBuckets upload method')
								Logger( ).write( exception )
								st.error( f'Upload failed: {exception.info}' )
			
			active_bucket_label = str(
				st.session_state.get( 'bucket_selected_label', '' ) or '' ).strip( )
			active_bucket_id = str( st.session_state.get( 'bucket_id', '' ) or '' ).strip( )
			if active_bucket_id:
				st.info( f'Active Cloud Bucket: {active_bucket_label or active_bucket_id}' )
			else:
				st.info( 'Select a Cloud Bucket to provide bucket context to the assistant.' )
		
		st.markdown( cfg.BLUE_DIVIDER, unsafe_allow_html=True )
		
		# ------------------------------------------------------------------
		# Conversation History
		# ------------------------------------------------------------------
		for message in st.session_state.get( 'bucket_messages', [ ] ):
			if not isinstance( message, dict ):
				continue
			
			message_role = str( message.get( 'role', 'assistant' ) or 'assistant' ).strip( )
			message_content = str( message.get( 'content', '' ) or '' ).strip( )
			if not message_content:
				continue
			
			message_avatar = (cfg.JENI if message_role == 'assistant' else None)
			with st.chat_message( message_role, avatar=message_avatar ):
				st.markdown( message_content )
		
		# ------------------------------------------------------------------
		# Chat Input
		# ------------------------------------------------------------------
		bucket_prompt = st.chat_input( 'Enter a Google Cloud Buckets request …',
			key='bucket_chat_input', disabled=not bucket_model )
		
		if (bucket_prompt is not None and str( bucket_prompt ).strip( )):
			bucket_prompt = str( bucket_prompt ).strip( )
			active_bucket_id = str( st.session_state.get( 'bucket_id', '' ) or '' ).strip( )
			active_bucket_label = str(
				st.session_state.get( 'bucket_selected_label', '' ) or '' ).strip( )
			
			st.session_state[ 'bucket_messages' ].append(
				{ 'role': 'user', 'content': bucket_prompt, } )
			
			with st.chat_message( 'assistant', avatar=cfg.JENI ):
				with st.spinner( 'Processing Google Cloud Buckets request…' ):
					try:
						stream_buffer = [ ]
						stream_placeholder = st.empty( )
						response_text = run_bucket_chat_query( prompt=bucket_prompt,
							selected_bucket_id=active_bucket_id,
							selected_bucket_label=active_bucket_label, )
						
						stream_placeholder.markdown( response_text )
						st.session_state[ 'bucket_messages' ].append(
							{ 'role': 'assistant', 'content': response_text, } )
						
						
						st.session_state[ 'last_sources' ] = [ ]
						st.session_state[ 'last_answer' ] = response_text
					
					except Exception as e:
						exception = (e if isinstance( e, Error ) else Error( e ))
						st.error( 'Google Cloud Buckets request failed: '
						          f'{exception.info}' )
		
		st.button( label='Clear Messages', key='bucket_clear_messages', icon='🧹', width='content',
			on_click=clear_bucket_messages )

# ======================================================================================
# PROMPT ENGINEERING MODE
# ======================================================================================
elif mode == 'Prompt Engineering':
	TABLE = 'Prompts'
	PAGE_SIZE = 10
	for key, value in { 'pe_page': 1, 'pe_search': '', 'pe_category_filter': '',
		'pe_sort_col': 'ID', 'pe_sort_dir': 'ASC', 'pe_selected_id': None, 'pe_title': '',
		'pe_name': '', 'pe_category': '', 'pe_text': '', }.items( ):
		st.session_state.setdefault( key, value )
	
	def reset_prompt_selection( ) -> None:
		st.session_state[ 'pe_selected_id' ] = None
		st.session_state[ 'pe_title' ] = ''
		st.session_state[ 'pe_name' ] = ''
		st.session_state[ 'pe_category' ] = ''
		st.session_state[ 'pe_text' ] = ''
	
	def load_prompt_for_editing( prompt_id: int ) -> None:
		record = fetch_prompt_by_id( prompt_id )
		if record is None:
			raise ValueError( f'Prompt ID {prompt_id} was not found.' )
		st.session_state[ 'pe_selected_id' ] = record[ 'ID' ]
		st.session_state[ 'pe_title' ] = record[ 'Title' ]
		st.session_state[ 'pe_name' ] = record[ 'Name' ]
		st.session_state[ 'pe_category' ] = record[ 'Category' ]
		st.session_state[ 'pe_text' ] = record[ 'Text' ]
	
	left, center, right = st.columns( [ 0.05, 0.90, 0.05 ] )
	with center:
		st.subheader( '📝 Prompt Engineering', help=cfg.PROMPT_ENGINEERING )
		st.divider( )
		
		categories = fetch_prompt_categories( cfg.DB_PATH )
		f1, f2, f3, f4 = st.columns( [ 0.38, 0.26, 0.18, 0.18 ] )
		with f1:
			st.text_input( 'Search', key='pe_search', placeholder='Title, Name, Category, '
			                                                      'or Text' )
		with f2:
			st.selectbox( 'Category', options=[ '' ] + categories,
				format_func=lambda value: 'All Categories' if value == '' else value,
				key='pe_category_filter' )
		with f3:
			st.selectbox( 'Sort by', [ 'ID', 'Title', 'Name', 'Category', 'Text' ],
				key='pe_sort_col' )
		with f4:
			st.selectbox( 'Direction', [ 'ASC', 'DESC' ], key='pe_sort_dir' )
		
		clauses = [ ]
		params: List[ Any ] = [ ]
		search_value = str( st.session_state.pe_search or '' ).strip( )
		if search_value:
			clauses.append(
				'("Title" LIKE ? OR "Name" LIKE ? OR "Category" LIKE ? OR "Text" LIKE ?)' )
			params.extend( [ f'%{search_value}%' ] * 4 )
		if st.session_state.pe_category_filter:
			clauses.append( 'TRIM("Category") = ? COLLATE NOCASE' )
			params.append( st.session_state.pe_category_filter )
		where_sql = f'WHERE {" AND ".join( clauses )}' if clauses else ''
		sort_col = st.session_state.pe_sort_col
		sort_dir = st.session_state.pe_sort_dir
		
		with sqlite3.connect( cfg.DB_PATH ) as conn:
			total_rows = \
			conn.execute( f'SELECT COUNT(*) FROM "{TABLE}" {where_sql}', params ).fetchone( )[ 0 ]
		total_pages = max( 1, math.ceil( total_rows / PAGE_SIZE ) )
		st.session_state.pe_page = min( max( 1, st.session_state.pe_page ), total_pages )
		offset = (st.session_state.pe_page - 1) * PAGE_SIZE
		query = (f'SELECT "ID", "Title", "Name", "Category", "Text" FROM "{TABLE}" '
		         f'{where_sql} ORDER BY "{sort_col}" {sort_dir} LIMIT ? OFFSET ?')
		with sqlite3.connect( cfg.DB_PATH ) as conn:
			rows = conn.execute( query, params + [ PAGE_SIZE, offset ] ).fetchall( )
		
		df = pd.DataFrame( [
			{ 'Selected': row[ 0 ] == st.session_state.pe_selected_id, 'ID': row[ 0 ],
				'Title': row[ 1 ], 'Name': row[ 2 ], 'Category': row[ 3 ], 'Text': row[ 4 ], } for
			row in rows ] )
		edited = st.data_editor( df, hide_index=True, use_container_width=True,
			disabled=[ 'ID', 'Title', 'Name', 'Category', 'Text' ], key='prompt_table' )
		if isinstance( edited, pd.DataFrame ) and not edited.empty:
			selected = edited.loc[ edited[ 'Selected' ] == True ]
			if len( selected ) == 1:
				selected_id = int( selected.iloc[ 0 ][ 'ID' ] )
				if selected_id != st.session_state.pe_selected_id:
					load_prompt_for_editing( selected_id )
			elif len( selected ) > 1:
				st.warning( 'Select exactly one prompt row.' )
		
		p1, p2, p3 = st.columns( [ 0.25, 0.50, 0.25 ] )
		with p1:
			if st.button( '◀ Previous', disabled=st.session_state.pe_page <= 1, width='stretch',
					key='pe_previous' ):
				st.session_state.pe_page -= 1
				st.rerun( )
		with p2:
			st.markdown(
				f'Page **{st.session_state.pe_page}** of **{total_pages}** — {total_rows:,} prompts' )
		with p3:
			if st.button( 'Next ▶', disabled=st.session_state.pe_page >= total_pages,
					width='stretch', key='pe_next' ):
				st.session_state.pe_page += 1
				st.rerun( )
		
		st.markdown( cfg.BLUE_DIVIDER, unsafe_allow_html=True )
		with st.expander( '🖊️ Prompt Editor', expanded=True ):
			c1, c2, c3 = st.columns( [ 0.15, 0.35, 0.50 ] )
			with c1:
				st.text_input( 'ID', value=str( st.session_state.pe_selected_id or '' ),
					disabled=True )
			with c2:
				st.text_input( 'Title', key='pe_title', max_chars=80 )
			with c3:
				st.text_input( 'Name', key='pe_name', max_chars=80 )
			st.text_input( 'Category', key='pe_category', max_chars=80 )
			st.text_area( 'Text', key='pe_text', height=260, max_chars=2040 )
			
			b1, b2, b3 = st.columns( 3 )
			with b1:
				label = '💾 Save Changes' if st.session_state.pe_selected_id else '➕ Create Prompt'
				if st.button( label, key='pe_save', width='stretch' ):
					try:
						payload = { 'Title': st.session_state.pe_title,
							'Name': st.session_state.pe_name,
							'Category': st.session_state.pe_category,
							'Text': st.session_state.pe_text }
						if st.session_state.pe_selected_id:
							update_prompt( int( st.session_state.pe_selected_id ), payload )
						else:
							insert_prompt( payload )
						reset_prompt_selection( )
						st.rerun( )
					except Exception as e:
						st.error( f'Save failed: {e}' )
			with b2:
				if st.button( 'Delete', disabled=not bool( st.session_state.pe_selected_id ),
						key='pe_delete', width='stretch' ):
					delete_prompt( int( st.session_state.pe_selected_id ) )
					reset_prompt_selection( )
					st.rerun( )
			with b3:
				st.button( '🧹 Clear Selection', on_click=reset_prompt_selection, key='pe_clear',
					width='stretch' )

# ======================================================================================
# EXPORT MODE
# ======================================================================================
elif mode == 'Data Export':
	left, center, right = st.columns( [ 0.05, 0.90, 0.05 ] )
	with center:
		st.subheader( '📭  Export' )
		st.divider( )
		
		# -----------------------------------
		# Prompt export (System Instructions)
		st.caption( 'System Prompt' )
		export_format = st.radio( 'Export Format', options=[ 'XML-Delimited', 'Markdown' ],
			horizontal=True, help='Choose how system instructions should be exported.' )
		prompt_text: str = st.session_state.get( 'system_prompt', '' )
		if export_format == 'Markdown':
			try:
				export_text: str = convert_xml( prompt_text )
				export_filename: str = 'Buddy_Instructions.md'
			except Exception as exc:
				st.error( f'Markdown conversion failed: {exc}' )
				export_text = ''
				export_filename = ''
		else:
			export_text = prompt_text
			export_filename = 'Buddy_System_Instructions.xml'
		
		st.download_button( label='Download System Instructions', data=export_text,
			file_name=export_filename, mime='text/plain',
			disabled=not bool( export_text.strip( ) ) )
		
		# -----------------------------
		# Existing chat history export
		st.divider( )
		st.markdown( '###### Chat History' )
		
		hist = load_history( )
		md_history = '\n\n'.join( [ f'**{role.upper( )}**\n{content}' for role, content in hist ] )
		
		st.download_button( 'Download Chat History (Markdown)', md_history, 'buddy_chat.md',
			mime='text/markdown' )
		
		buf = io.BytesIO( )
		pdf = canvas.Canvas( buf, pagesize=LETTER )
		y = 750
		
		for role, content in hist:
			pdf.drawString( 40, y, f'{role.upper( )}: {content[ :90 ]}' )
			y -= 14
			if y < 50:
				pdf.showPage( )
				y = 750
		
		pdf.save( )
		
		st.download_button( 'Download Chat History (PDF)', buf.getvalue( ), 'jeni_chat.pdf',
			mime='application/pdf' )

# ======================================================================================
# DATA MANAGEMENT MODE
# ======================================================================================
elif mode == 'Data Management':
	left, center, right = st.columns( [ 0.05, 0.90, 0.05 ] )
	with center:
		st.subheader( '🏛️ Data Management', help=cfg.DATA_MANAGEMENT )
		tabs = st.tabs( [ '📥 Import', '🗂 Browse', '💉 CRUD', '📊 Explore', '🔎 Filter',
			'🧮 Aggregate', '📈 Visualize', '⚙ Admin', '🧠 SQL' ] )
		
		# ------------------------------------------------------------------------------
		# UPLOAD TAB
		# ------------------------------------------------------------------------------
		with tabs[ 0 ]:
			upl_c1, upl_c2 = st.columns( [ 0.75, 0.25 ] )
			with upl_c1:
				uploaded_file = st.file_uploader( 'Upload Excel File', type=[ 'xlsx' ] )
			
			with upl_c2:
				overwrite = st.checkbox( 'Overwrite Existing Tables', value=True )
			
			if uploaded_file:
				try:
					sheets = pd.read_excel( uploaded_file, sheet_name=None )
					with create_connection( ) as conn:
						conn.execute( 'BEGIN' )
						for sheet_name, df in sheets.items( ):
							table_name = create_identifier( sheet_name )
							if overwrite:
								conn.execute( f'DROP TABLE IF EXISTS "{table_name}"' )
							
							# --- Create Table ---
							columns = [ ]
							df.columns = [ create_identifier( c ) for c in df.columns ]
							for col in df.columns:
								sql_type = get_sqlite_type( df[ col ].dtype )
								columns.append( f'"{col}" {sql_type}' )
							
							create_stmt = (f'CREATE TABLE "{table_name}" '
							               f'({", ".join( columns )});')
							
							conn.execute( create_stmt )
							
							# --- Insert Data ---
							placeholders = ", ".join( [ "?" ] * len( df.columns ) )
							insert_stmt = (f'INSERT INTO "{table_name}" VALUES ({placeholders});')
							
							conn.executemany( insert_stmt,
								df.where( pd.notnull( df ), None ).values.tolist( ) )
						
						conn.commit( )
					
					st.success( 'Import completed successfully (transaction committed).' )
					st.rerun( )
				
				except Exception as e:
					try:
						conn.rollback( )
					except:
						pass
					st.error( f'Import failed — transaction rolled back.\n\n{e}' )
		
		# ------------------------------------------------------------------------------
		# BROWSE TAB
		# ------------------------------------------------------------------------------
		with tabs[ 1 ]:
			tables = list_tables( )
			if tables:
				table = st.selectbox( 'Table', tables, key='table_name' )
				df = read_table( table )
				st.data_editor( df, key='dm_browse_table' )
			else:
				st.info( 'No tables available.' )
		
		# ------------------------------------------------------------------------------
		# CRUD (Schema-Aware)
		# ------------------------------------------------------------------------------
		with tabs[ 2 ]:
			tables = list_tables( )
			if not tables:
				st.info( 'No tables available.' )
			else:
				crud_header_c1, crud_header_c2, crud_header_c3 = st.columns( [ 0.45, 0.25, 0.30 ],
					border=True )
				
				with crud_header_c1:
					table = st.selectbox( 'Select Table', tables, key='crud_table' )
				
				df = read_table( table )
				schema = create_schema( table )
				
				type_map = { col[ 1 ]: col[ 2 ].upper( ) for col in schema if col[ 1 ] != 'rowid' }
				
				with crud_header_c2:
					st.metric( 'Rows', len( df.index ) )
				
				with crud_header_c3:
					st.metric( 'Columns', len( type_map ) )
				
				st.divider( )
				
				insert_col, update_col = st.columns( [ 0.50, 0.50 ], border=True )
				
				# ------------------------------------------------------------------
				# INSERT
				# ------------------------------------------------------------------
				with insert_col:
					st.subheader( 'Insert Row' )
					insert_data = { }
					
					for column, col_type in type_map.items( ):
						if 'INT' in col_type:
							insert_data[ column ] = st.number_input( column, step=1,
								key=f'ins_{table}_{column}' )
						
						elif 'REAL' in col_type:
							insert_data[ column ] = st.number_input( column, format='%.6f',
								key=f'ins_{table}_{column}' )
						
						elif 'BOOL' in col_type:
							insert_data[ column ] = 1 if st.checkbox( column,
								key=f'ins_{table}_{column}' ) else 0
						
						else:
							insert_data[ column ] = st.text_input( column,
								key=f'ins_{table}_{column}' )
					
					if st.button( 'Insert Row', key=f'insert_row_{table}',
							use_container_width=True ):
						cols = list( insert_data.keys( ) )
						quoted_cols = [ f'"{c}"' for c in cols ]
						placeholders = ', '.join( [ '?' ] * len( cols ) )
						stmt = (f'INSERT INTO "{table}" ({", ".join( quoted_cols )}) '
						        f'VALUES ({placeholders});')
						
						with create_connection( ) as conn:
							conn.execute( stmt, list( insert_data.values( ) ) )
							conn.commit( )
						
						st.success( 'Row inserted.' )
						st.rerun( )
				
				# ------------------------------------------------------------------
				# UPDATE
				# ------------------------------------------------------------------
				with update_col:
					st.subheader( 'Update Row' )
					rowid = st.number_input( 'Row ID', min_value=1, step=1,
						key=f'crud_update_rowid_{table}' )
					
					update_data = { }
					
					for column, col_type in type_map.items( ):
						if 'INT' in col_type:
							val = st.number_input( column, step=1, key=f'upd_{table}_{column}' )
							update_data[ column ] = val
						
						elif 'REAL' in col_type:
							val = st.number_input( column, format='%.6f',
								key=f'upd_{table}_{column}' )
							update_data[ column ] = val
						
						elif 'BOOL' in col_type:
							val = 1 if st.checkbox( column, key=f'upd_{table}_{column}' ) else 0
							update_data[ column ] = val
						
						else:
							val = st.text_input( column, key=f'upd_{table}_{column}' )
							update_data[ column ] = val
					
					if st.button( 'Update Row', key=f'update_row_{table}',
							use_container_width=True ):
						set_clause = ', '.join( [ f'"{c}"=?' for c in update_data ] )
						stmt = f'UPDATE "{table}" SET {set_clause} WHERE rowid=?;'
						
						with create_connection( ) as conn:
							conn.execute( stmt, list( update_data.values( ) ) + [ rowid ] )
							conn.commit( )
						
						st.success( 'Row updated.' )
						st.rerun( )
				
				st.divider( )
				
				delete_col, preview_col = st.columns( [ 0.35, 0.65 ], border=True )
				
				# ------------------------------------------------------------------
				# DELETE
				# ------------------------------------------------------------------
				with delete_col:
					st.subheader( 'Delete Row' )
					delete_id = st.number_input( 'Row ID to Delete', min_value=1, step=1,
						key=f'crud_delete_rowid_{table}' )
					
					if st.button( 'Delete Row', key=f'delete_row_{table}',
							use_container_width=True ):
						with create_connection( ) as conn:
							conn.execute( f'DELETE FROM "{table}" WHERE rowid=?;', (delete_id,) )
							conn.commit( )
						
						st.success( 'Row deleted.' )
						st.rerun( )
				
				# ------------------------------------------------------------------
				# PREVIEW
				# ------------------------------------------------------------------
				with preview_col:
					st.subheader( 'Current Data Preview' )
					st.data_editor( df.head( 25 ), key=f'dm_crud_preview_{table}',
						use_container_width=True, disabled=True )
		
		# ------------------------------------------------------------------------------
		# EXPLORE
		# ------------------------------------------------------------------------------
		with tabs[ 3 ]:
			tables = list_tables( )
			if tables:
				exp_c1, exp_c2, exp_c3 = st.columns( [ 0.33, 0.33, 0.33 ], border=True )
				with exp_c1:
					table = st.selectbox( 'Table', tables, key='explore_table' )
				
				with exp_c2:
					page_size = st.slider( 'Rows per page', 10, 500, 50 )
				
				with exp_c3:
					page = st.number_input( 'Page', min_value=1, step=1 )
					offset = (page - 1) * page_size
					df_page = read_table( table, page_size, offset )
				
				st.divider( )
				
				st.data_editor( df_page, key='dm_explore_table' )
		
		# ------------------------------------------------------------------------------
		# FILTER
		# ------------------------------------------------------------------------------
		with tabs[ 4 ]:
			tables = list_tables( )
			if tables:
				ftr_c1, ftr_c2, ftr_c3 = st.columns( [ 0.33, 0.33, 0.33 ], border=True )
				with ftr_c1:
					table = st.selectbox( 'Table', tables, key='select_filter_table' )
				
				with ftr_c2:
					df = read_table( table )
					column = st.selectbox( 'Column', df.columns )
				
				with ftr_c3:
					value = st.text_input( 'Contains' )
					if value:
						df = df[ df[ column ].astype( str ).str.contains( value ) ]
				
				st.data_editor( df, key='dm_filter_table' )
		
		# ------------------------------------------------------------------------------
		# AGGREGATE
		# ------------------------------------------------------------------------------
		with tabs[ 5 ]:
			tables = list_tables( )
			if tables:
				table = st.selectbox( 'Table', tables, key='agg_table' )
				df = read_table( table )
				numeric_cols = df.select_dtypes( include=[ 'number' ] ).columns.tolist( )
				if numeric_cols:
					col = st.selectbox( 'Column', numeric_cols )
					agg = st.selectbox( 'Function', [ 'SUM', 'AVG', 'COUNT' ] )
					if agg == 'SUM':
						st.metric( 'Result', df[ col ].sum( ) )
					elif agg == 'AVG':
						st.metric( 'Result', df[ col ].mean( ) )
					elif agg == 'COUNT':
						st.metric( 'Result', df[ col ].count( ) )
		
		# ------------------------------------------------------------------------------
		# VISUALIZE
		# ------------------------------------------------------------------------------
		with tabs[ 6 ]:
			tables = list_tables( )
			if tables:
				table = st.selectbox( 'Table', tables, key='viz_table' )
				df = read_table( table )
				create_visualization( df )
		
		# ------------------------------------------------------------------------------
		# ADMIN
		# ------------------------------------------------------------------------------
		with tabs[ 7 ]:
			tables = list_tables( )
			if tables:
				table = st.selectbox( 'Table', tables, key='admin_table' )
			
			st.divider( )
			
			st.subheader( 'Data Profiling' )
			tables = list_tables( )
			if tables:
				table = st.selectbox( 'Select Table', tables, key='profile_table' )
				if st.button( 'Generate Profile' ):
					profile_df = create_profile_table( table )
					render_table( profile_df )
			
			st.subheader( 'Drop Table' )
			
			tables = list_tables( )
			if tables:
				table = st.selectbox( 'Select Table to Drop', tables, key='admin_drop_table' )
				
				# Initialize confirmation state
				if 'dm_confirm_drop' not in st.session_state:
					st.session_state.dm_confirm_drop = False
				
				# Step 1: Initial Drop click
				if st.button( 'Drop Table', key='admin_drop_button' ):
					st.session_state.dm_confirm_drop = True
				
				# Step 2: Confirmation UI
				if st.session_state.dm_confirm_drop:
					st.warning( f'You are about to permanently delete table {table}. '
					            'This action cannot be undone.' )
					
					col1, col2 = st.columns( 2 )
					
					if col1.button( 'Confirm Drop', key='admin_confirm_drop' ):
						try:
							drop_table( table )
							st.success( f'Table {table} dropped successfully.' )
						except Exception as e:
							st.error( f'Drop failed: {e}' )
						
						st.session_state.dm_confirm_drop = False
						st.rerun( )
					
					if col2.button( 'Cancel', key='admin_cancel_drop' ):
						st.session_state.dm_confirm_drop = False
						st.rerun( )
				
				df = read_table( table )
				col = st.selectbox( 'Create Index On', df.columns )
				
				if st.button( 'Create Index' ):
					create_index( table, col )
					st.success( 'Index created.' )
			
			st.divider( )
			
			st.subheader( 'Create Custom Table' )
			new_table_name = st.text_input( 'Table Name' )
			column_count = st.number_input( 'Number of Columns', min_value=1, max_value=20,
				value=1 )
			columns = [ ]
			for i in range( column_count ):
				st.markdown( f'### Column {i + 1}' )
				col_name = st.text_input( 'Column Name', key=f'col_name_{i}' )
				col_type = st.selectbox( 'Column Type', [ 'INTEGER', 'REAL', 'TEXT' ],
					key=f'col_type_{i}' )
				
				not_null = st.checkbox( 'NOT NULL', key=f'not_null_{i}' )
				primary_key = st.checkbox( 'PRIMARY KEY', key=f'pk_{i}' )
				auto_inc = st.checkbox( 'AUTOINCREMENT (INTEGER only)', key=f'ai_{i}' )
				
				columns.append( { 'name': col_name, 'type': col_type, 'not_null': not_null,
					'primary_key': primary_key, 'auto_increment': auto_inc } )
			
			if st.button( 'Create Table' ):
				try:
					create_custom_table( new_table_name, columns )
					st.success( 'Table created successfully.' )
					st.rerun( )
				
				except Exception as e:
					st.error( f'Error: {e}' )
			
			st.divider( )
			st.subheader( 'Schema Viewer' )
			
			tables = list_tables( )
			if tables:
				table = st.selectbox( 'Select Table', tables, key='schema_view_table' )
				
				# Column schema
				schema = create_schema( table )
				schema_df = pd.DataFrame( schema,
					columns=[ 'cid', 'name', 'type', 'notnull', 'default', 'pk' ] )
				
				st.markdown( "### Columns" )
				st.data_editor( make_display_safe( schema_df ), hide_index=True,
					use_container_width=True, disabled=True )
				
				# Row count
				with create_connection( ) as conn:
					count = conn.execute( f'SELECT COUNT(*) FROM "{table}"' ).fetchone( )[ 0 ]
				
				st.metric( "Row Count", f"{count:,}" )
				
				# Indexes
				indexes = get_indexes( table )
				if indexes:
					idx_df = pd.DataFrame( indexes,
						columns=[ 'seq', 'name', 'unique', 'origin', 'partial' ] )
					st.markdown( "### Indexes" )
					st.data_editor( make_display_safe( idx_df ), hide_index=True,
						use_container_width=True, disabled=True )
				else:
					st.info( "No indexes defined." )
			
			st.divider( )
			st.subheader( "ALTER TABLE Operations" )
			
			tables = list_tables( )
			if tables:
				table = st.selectbox( 'Select Table', tables, key='alter_table_select' )
				operation = st.selectbox( 'Operation',
					[ 'Add Column', 'Rename Column', 'Rename Table', 'Drop Column' ] )
				
				if operation == 'Add Column':
					new_col = st.text_input( 'Column Name' )
					col_type = st.selectbox( 'Column Type', [ 'INTEGER', 'REAL', 'TEXT' ] )
					
					if st.button( 'Add Column' ):
						add_column( table, new_col, col_type )
						st.success( 'Column added.' )
						st.rerun( )
				
				elif operation == 'Rename Column':
					schema = create_schema( table )
					col_names = [ col[ 1 ] for col in schema ]
					
					old_col = st.selectbox( 'Column to Rename', col_names )
					new_col = st.text_input( 'New Column Name' )
					
					if st.button( 'Rename Column' ):
						rename_column( table, old_col, new_col )
						st.success( 'Column renamed.' )
						st.rerun( )
				
				elif operation == 'Rename Table':
					new_name = st.text_input( 'New Table Name' )
					
					if st.button( 'Rename Table' ):
						rename_table( table, new_name )
						st.success( 'Table renamed.' )
						st.rerun( )
				
				elif operation == 'Drop Column':
					schema = create_schema( table )
					col_names = [ col[ 1 ] for col in schema ]
					
					drop_col = st.selectbox( 'Column to Drop', col_names )
					
					if st.button( 'Drop Column' ):
						drop_column( table, drop_col )
						st.success( 'Column dropped.' )
						st.rerun( )
		
		# ------------------------------------------------------------------------------
		# SQL
		# ------------------------------------------------------------------------------
		with tabs[ 8 ]:
			st.subheader( 'SQL Console' )
			query = st.text_area( 'Enter SQL Query' )
			if st.button( 'Run Query' ):
				if not is_safe_query( query ):
					st.error( 'Query blocked: Only read-only SELECT statements are allowed.' )
				else:
					try:
						start_time = time.perf_counter( )
						with create_connection( ) as conn:
							result = pd.read_sql_query( query, conn )
						
						end_time = time.perf_counter( )
						elapsed = end_time - start_time
						
						# ----------------------------------------------------------
						# Display Results
						# ----------------------------------------------------------
						st.dataframe( result, use_container_width=True )
						row_count = len( result )
						
						# ----------------------------------------------------------
						# Execution Metrics
						# ----------------------------------------------------------
						col1, col2 = st.columns( 2 )
						col1.metric( 'Rows Returned', f'{row_count:,}' )
						col2.metric( 'Execution Time (seconds)', f'{elapsed:.6f}' )
						
						# Optional slow query warning
						if elapsed > 2.0:
							st.warning( 'Slow query detected (> 2 seconds). Consider indexing.' )
						
						# ----------------------------------------------------------
						# Download
						# ----------------------------------------------------------
						if not result.empty:
							csv = result.to_csv( index=False ).encode( 'utf-8' )
							st.download_button( 'Download CSV', csv, 'query_results.csv',
								'text/csv' )
					
					except Exception as e:
						st.error( f'Execution failed: {e}' )

# ======================================================================================
# FOOTER — SECTION
# ======================================================================================
st.markdown( """
    <style>
    .block-container {
        padding-bottom: 3rem;
    }
    </style>
    """, unsafe_allow_html=True )

# ---- Fixed Container
st.markdown( """
    <style>
    .boo-status-bar {
        position: fixed;
        bottom: 0;
        left: 0;
        width: 100%;
		background-color: rgba(27, 27, 27, 0.95);
		border-top: 1px solid #4d4d4d;
        padding: 10px 16px;
        font-size: 0.80rem;
		color: #4aa2f7;
        z-index: 1000;
    }
    .boo-status-inner {
        display: flex;
        justify-content: space-between;
        align-items: center;
        max-width: 100%;
    }
    </style>
    """, unsafe_allow_html=True, )

# ======================================================================================
# FOOTER RENDERING
# ======================================================================================
_mode_to_model_key = { 'Text': 'text_model', 'Images': 'image_model', 'Audio': 'audio_model',
	'Embedding': 'embedding_model', 'Document Q&A': 'docqna_model', 'Files': 'files_model',
	'File Search Stores': 'stores_model', 'Google Cloud Buckets': 'bucket_model',
	'Prompt Engineering': 'text_model', 'Data Management': 'text_model' }

provider_val = st.session_state.get( 'provider', 'Gemini' )
mode_val = mode or '—'
model_key = _mode_to_model_key.get( mode )
active_model = st.session_state.get( model_key ) if model_key else None
right_parts = [ ]
if active_model is not None:
	right_parts.append( f'Model: {active_model}' )

# ======================================================================================
# Rendered Variables
# ======================================================================================
if mode == 'Text':
	temperature = st.session_state.get( 'text_temperature' )
	top_p = st.session_state.get( 'text_top_percent' )
	top_k = st.session_state.get( 'text_top_k' )
	freq = st.session_state.get( 'text_frequency_penalty' )
	presence = st.session_state.get( 'text_presence_penalty' )
	number = st.session_state.get( 'text_number' )
	stream = st.session_state.get( 'text_stream' )
	tools = st.session_state.get( 'text_tools' )
	tool_choice = st.session_state.get( 'text_tool_choice' )
	background = st.session_state.get( 'text_background' )
	messages = st.session_state.get( 'text_messages' )
	max_tokens = st.session_state.get( 'text_max_tokens' )
	max_urls = st.session_state.get( 'text_max_urls' )
	response_format = st.session_state.get( 'text_response_format' )
	reasoning = st.session_state.get( 'text_reasoning' )
	safety = st.session_state.get( 'text_safety_profile' )
	
	if temperature is not None and float( temperature ) != 0.0:
		right_parts.append( f'Temp: {float( temperature ): .1%}'.replace( ': ', ':' ) )
	
	if top_p is not None and float( top_p ) > 0.0:
		right_parts.append( f'Top-P: {float( top_p ): .1%}'.replace( ': ', ':' ) )
	
	if top_k is not None and int( top_k ) > 0:
		right_parts.append( f'Top-K: {int( top_k )}' )
	
	if freq is not None and float( freq ) != 0.0:
		right_parts.append( f'Freq: {float( freq ):.2f}' )
	
	if presence is not None and float( presence ) != 0.0:
		right_parts.append( f'Presence: {float( presence ):.2f}' )
	
	if number is not None and int( number ) > 0:
		right_parts.append( f'N: {int( number )}' )
	
	if max_tokens is not None and int( max_tokens ) > 0:
		right_parts.append( f'Max Tokens: {int( max_tokens )}' )
	
	if max_urls is not None and int( max_urls ) > 0:
		right_parts.append( f'Max URLs: {int( max_urls )}' )
	
	if response_format is not None and str( response_format ).strip( ):
		right_parts.append( f'Format: {str( response_format ).strip( )}' )
	
	if stream:
		right_parts.append( 'Stream: On' )
	
	if tools is not None and len( tools ) > 0:
		right_parts.append( f'Tools: {len( tools )}' )
	
	if tool_choice is not None and str( tool_choice ).strip( ):
		right_parts.append( f'Tool Choice: {str( tool_choice ).strip( )}' )
	
	if reasoning is not None and str( reasoning ).strip( ):
		right_parts.append( f'Reasoning: {str( reasoning ).strip( )}' )
	
	if safety is not None and str( safety ).strip( ):
		right_parts.append( f'Safety: {str( safety ).strip( )}' )
	
	if background:
		right_parts.append( 'Background: On' )
	
	if messages is not None and len( messages ) > 0:
		right_parts.append( f'Messages: {len( messages )}' )

elif mode == 'Images':
	image_mode = st.session_state.get( 'image_mode' )
	image_size = st.session_state.get( 'image_size' )
	image_aspect_ratio = st.session_state.get( 'image_aspect_ratio' )
	image_number = st.session_state.get( 'image_number' )
	image_max_tokens = st.session_state.get( 'image_max_tokens' )
	image_temperature = st.session_state.get( 'image_temperature' )
	image_top_percent = st.session_state.get( 'image_top_percent' )
	image_mime_type = st.session_state.get( 'image_mime_type' )
	image_modality = st.session_state.get( 'image_modality' )
	image_grounded = st.session_state.get( 'image_grounded' )
	image_image_search = st.session_state.get( 'image_image_search' )
	image_tools = st.session_state.get( 'image_tools' )
	image_input = st.session_state.get( 'image_input' )
	
	if image_mode is not None and str( image_mode ).strip( ):
		right_parts.append( f'Mode: {image_mode}' )
	
	if image_aspect_ratio is not None and str( image_aspect_ratio ).strip( ):
		right_parts.append( f'Aspect: {image_aspect_ratio}' )
	elif image_size is not None and str( image_size ).strip( ):
		right_parts.append( f'Size: {image_size}' )
	
	if image_temperature is not None:
		right_parts.append( f'Temp: {image_temperature:.1%}' )
	
	if image_top_percent is not None:
		right_parts.append( f'Top-P: {image_top_percent:.1%}' )
	
	if image_number is not None:
		right_parts.append( f'N: {image_number}' )
	
	if image_max_tokens is not None:
		right_parts.append( f'Max Tokens: {image_max_tokens}' )
	
	if image_mime_type is not None and str( image_mime_type ).strip( ):
		right_parts.append( f'MIME: {image_mime_type}' )
	
	if image_modality is not None and str( image_modality ).strip( ):
		right_parts.append( f'Modality: {image_modality}' )
	
	if image_grounded:
		right_parts.append( 'Grounded: On' )
	
	if image_image_search:
		right_parts.append( 'Image Search: On' )
	
	if image_tools:
		right_parts.append( f'Tools: {len( image_tools )}' )
	
	if image_input:
		right_parts.append( f'Messages: {len( image_input )}' )

elif mode == 'Audio':
	audio_task = st.session_state.get( 'audio_task' )
	audio_format = st.session_state.get( 'audio_format' )
	audio_top_p = st.session_state.get( 'audio_top_percent' )
	audio_freq = st.session_state.get( 'audio_frequency_penalty' )
	audio_presence = st.session_state.get( 'audio_presence_penalty' )
	audio_temperature = st.session_state.get( 'audio_temperature' )
	audio_stream = st.session_state.get( 'audio_stream' )
	audio_store = st.session_state.get( 'audio_store' )
	audio_input_mode = st.session_state.get( 'audio_input' )
	audio_reasoning = st.session_state.get( 'audio_reasoning' )
	audio_tool_choice = st.session_state.get( 'audio_tool_choice' )
	audio_messages = st.session_state.get( 'audio_messages' )
	audio_background = st.session_state.get( 'audio_background' )
	audio_file = st.session_state.get( 'audio_file' )
	audio_rate = st.session_state.get( 'audio_rate' )
	audio_start = st.session_state.get( 'audio_start_time' )
	audio_end = st.session_state.get( 'audio_end_time' )
	audio_loop = st.session_state.get( 'audio_loop' )
	audio_play = st.session_state.get( 'audio_autoplay' )
	audio_voice = st.session_state.get( 'audio_voice' )
	audio_language = st.session_state.get( 'audio_language' )
	
	if audio_task:
		right_parts.append( f'Task: {audio_task}' )
	if audio_format:
		right_parts.append( f'Format: {audio_format}' )
	
	if audio_temperature is not None:
		right_parts.append( f'Temp: {audio_temperature:.1%}' )
	if audio_top_p is not None:
		right_parts.append( f'Top-P: {audio_top_p:.1%}' )
	if audio_freq is not None:
		right_parts.append( f'Freq: {audio_freq:.2f}' )
	if audio_presence is not None:
		right_parts.append( f'Presence: {audio_presence:.2f}' )
	
	if audio_stream:
		right_parts.append( 'Stream: On' )
	if audio_store:
		right_parts.append( 'Store: On' )
	if audio_reasoning:
		right_parts.append( 'Reasoning: On' )
	if audio_input_mode:
		right_parts.append( 'Input: Set' )
	if audio_tool_choice:
		right_parts.append( f'Tool Choice: {audio_tool_choice}' )
	if audio_messages:
		right_parts.append( f'Messages: {len( audio_messages )}' )
	if audio_background:
		right_parts.append( 'Background: On' )
	
	if audio_voice:
		right_parts.append( f'Voice: {audio_voice}' )
	if audio_language:
		right_parts.append( f'Language: {audio_language}' )
	if audio_rate is not None and audio_rate != '':
		right_parts.append( f'Rate: {audio_rate}' )
	if (audio_start or audio_end) and audio_end >= audio_start:
		right_parts.append( f'Trim: {audio_start}s–{audio_end}s' )
	if audio_loop:
		right_parts.append( 'Loop: On' )
	if audio_play:
		right_parts.append( 'Autoplay: On' )
	if audio_file:
		right_parts.append( 'File: Set' )

elif mode == 'Embeddings':
	model = st.session_state.get( 'embedding_model' )
	dimensions = st.session_state.get( 'embeddings_dimensions' )
	encoding = st.session_state.get( 'embeddings_encoding_format' )
	input_data = st.session_state.get( 'embeddings_text_input' )
	if model is not None:
		right_parts.append( f'Model: {model}' )
	
	if dimensions is not None:
		right_parts.append( f'Dim: {dimensions}' )
	
	if encoding is not None:
		right_parts.append( f'Format: {encoding}' )
	
	if input_data:
		right_parts.append( 'Input: Set' )

elif mode == 'Files':
	files_purpose = st.session_state.get( 'files_purpose' )
	files_type = st.session_state.get( 'files_type' )
	files_id = st.session_state.get( 'files_id' )
	files_url = st.session_state.get( 'files_url' )
	if files_purpose is not None:
		right_parts.append( f'Purpose: {files_purpose}' )
	
	if files_type is not None:
		right_parts.append( f'Type: {files_type}' )
	
	if files_id is not None:
		right_parts.append( f'File ID: {files_id}' )
	
	if files_url is not None:
		right_parts.append( 'URL: Set' )

elif mode == 'VectorStores':
	model = st.session_state.get( 'stores_model' )
	fmt = st.session_state.get( 'stores_response_format' )
	temperature = st.session_state.get( 'stores_temperature' )
	top_p = st.session_state.get( 'stores_top_percent' )
	freq = st.session_state.get( 'stores_frequency_penalty' )
	presence = st.session_state.get( 'stores_presence_penalty' )
	number = st.session_state.get( 'stores_number' )
	stream = st.session_state.get( 'stores_stream' )
	store = st.session_state.get( 'stores_store' )
	input_data = st.session_state.get( 'stores_input' )
	reasoning = st.session_state.get( 'stores_reasoning' )
	tool_choice = st.session_state.get( 'stores_tool_choice' )
	messages = st.session_state.get( 'stores_messages' )
	background = st.session_state.get( 'stores_background' )
	if model is not None:
		right_parts.append( f'Model: {model}' )
	
	if fmt is not None:
		right_parts.append( f'Format: {fmt}' )
	
	if temperature is not None:
		right_parts.append( f'Temp: {temperature}' )
	
	if top_p is not None:
		right_parts.append( f'Top-P: {top_p}' )
	
	if freq is not None:
		right_parts.append( f'Freq: {freq}' )
	
	if presence is not None:
		right_parts.append( f'Presence: {presence}' )
	
	if number is not None:
		right_parts.append( f'N: {number}' )
	
	if stream:
		right_parts.append( 'Stream: On' )
	
	if store:
		right_parts.append( 'Store: On' )
	
	if reasoning is not None:
		right_parts.append( f'Reasoning: {reasoning}' )
	
	if tool_choice is not None:
		right_parts.append( f'Tool Choice: {tool_choice}' )
	
	if input_data:
		right_parts.append( 'Input: Set' )
	
	if messages:
		right_parts.append( 'Messages: Set' )
	
	if background:
		right_parts.append( 'Background: On' )

right_text = ' ◽ '.join( right_parts ) if right_parts else '—'

# ---- Rendering Method
st.markdown( f"""
    <div class="boo-status-bar">
        <div class="boo-status-inner">
            <span>{provider_val} — {mode_val}</span>
            <span>{right_text}</span>
        </div>
    </div>
    """, unsafe_allow_html=True, )
