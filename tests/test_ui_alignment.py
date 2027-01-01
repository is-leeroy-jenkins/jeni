"""Exercise Streamlit reruns with local documents and isolated provider calls."""

import io
import shutil
import sys
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import Mock, patch
from zipfile import ZipFile

import fitz
import numpy as np
import tiktoken
from PIL import Image
from streamlit.testing.v1 import AppTest

import config as cfg
import gemini


class AlignmentTests( unittest.TestCase ):
	"""Verify request arguments, visible controls and session state without credentials."""

	def setUp( self ) -> None:
		"""Isolate database writes, model loading and network calls for each app session."""
		folder = self.enterContext( tempfile.TemporaryDirectory( ) )
		database = shutil.copyfile( cfg.DB_PATH, Path( folder ) / 'test.db' )
		self.enterContext( patch.object( cfg, 'DB_PATH', str( database ) ) )
		self.enterContext( patch.object( cfg, 'GEMINI_API_KEY', 'offline' ) )
		embedder = Mock( )
		embedder.get_sentence_embedding_dimension.return_value = 3
		embedder.encode.side_effect = lambda texts, **kwargs: np.ones( (len( texts ), 3) )
		module = Mock( SentenceTransformer=Mock( return_value=embedder ) )
		self.enterContext( patch.dict( sys.modules, { 'sentence_transformers': module } ) )
		self.enterContext( patch.object( gemini.genai, 'Client' ) )
		self.enterContext( patch.object( gemini.storage, 'Client' ) )
		self.enterContext( patch.object( gemini.CloudBuckets, 'list_buckets', return_value=[ ] ) )
		self.enterContext( patch.object( gemini.FileSearch, 'refresh_collections',
			return_value={ 'Reports': 'fileSearchStores/reports' } ) )
		self.get_history = gemini.Chat.get_structured_history
		self.history = [ { 'type': 'model_output', 'content': [ ] } ]
		self.enterContext( patch.object( gemini.Chat, 'get_structured_history', return_value=self.history ) )
		self.enterContext( patch.object( gemini.Chat, 'get_grounding_sources', return_value=[ ] ) )
		self.generate_text = gemini.Chat.generate_text
		self.generate = self.enterContext( patch.object( gemini.Chat, 'generate_text', side_effect=self.respond ) )
		self.app = AppTest.from_file( str( Path( 'app.py' ).resolve( ) ), default_timeout=30 )
		self.render( )

	def respond( self, **request ) -> str:
		"""Emit two deltas when requested and return one complete assistant answer."""
		if request[ 'stream' ]:
			request[ 'stream_handler' ]( 'First ' )
			request[ 'stream_handler' ]( 'second' )
		else:
			self.assertIsNone( request[ 'stream_handler' ] )
		return 'First second'

	def render( self ) -> None:
		"""Run pending widget events and check both uncaught and displayed errors."""
		self.app.run( )
		self.assertEqual( [ item.message for item in self.app.exception ], [ ] )
		self.assertEqual( [ item.value for item in self.app.error ], [ ] )

	def test_document_lifecycle( self ) -> None:
		"""Verify retrieval, same-name replacement, isolation, stop parsing and unload."""
		app = self.app
		app.radio[ 0 ].set_value( 'Document Q&A' )
		self.render( )
		self.assertTrue( app.chat_input( key='docqna_chat_input' ).disabled )
		app.selectbox( key='docqna_model' ).set_value( 'gemini-3.6-flash' )
		app.file_uploader[ 0 ].upload( 'report.txt', b'First document' )
		app.toggle( key='docqna_stream' ).set_value( True )
		app.text_input( key='docqna_stops' ).set_value( 'END, STOP' )
		self.render( )
		app.chat_input( key='docqna_chat_input' ).set_value( 'Which document?' )
		self.render( )
		request = self.generate.call_args.kwargs
		self.assertIn( 'First document', request[ 'prompt' ] )
		self.assertEqual( request[ 'stops' ], [ 'END', 'STOP' ] )
		self.assertEqual( app.session_state[ 'docqna_gemini_history' ], self.history )
		self.assertEqual( len( app.session_state[ 'docqna_messages' ] ), 2 )
		if app.session_state[ 'docqna_vec_ready' ]:
			conn = app.session_state[ 'docqna_connection' ]
			self.assertEqual( conn.execute( 'PRAGMA database_list' ).fetchone( )[ 2 ], '' )
		app.file_uploader[ 0 ].clear( ).upload( 'report.txt', b'Second document' )
		self.render( )
		self.assertEqual( app.session_state[ 'docqna_gemini_history' ], [ ] )
		app.chat_input( key='docqna_chat_input' ).set_value( 'Which document?' )
		self.render( )
		request = self.generate.call_args.kwargs
		self.assertIn( 'Second document', request[ 'prompt' ] )
		self.assertNotIn( 'First document', request[ 'prompt' ] )
		next( button for button in app.button if button.label == 'Unload Document' ).click( )
		self.render( )
		self.render( )
		self.assertEqual( app.session_state[ 'doc_bytes' ], { } )
		self.assertEqual( app.session_state[ 'docqna_messages' ], [ ] )
		self.assertTrue( app.chat_input( key='docqna_chat_input' ).disabled )

	def test_document_formats( self ) -> None:
		"""Check the preview text used for indexing each supported document format."""
		self.app.radio[ 0 ].set_value( 'Document Q&A' )
		self.render( )
		docx = io.BytesIO( )
		with ZipFile( docx, 'w' ) as archive:
			archive.writestr( 'word/document.xml', '<document><p><t>Example</t></p></document>' )
		with fitz.open( ) as pdf:
			pdf.new_page( ).insert_text( (72, 72), 'Example' )
			data = pdf.tobytes( )
		for suffix, content in [ ('md', b'# Example'), ('docx', docx.getvalue( )), ('pdf', data) ]:
			self.app.file_uploader[ 0 ].clear( ).upload( 'test.' + suffix, content )
			self.render( )
			self.assertIn( 'Example', self.app.session_state[ 'docqna_text' ] )

	def test_grounded_chats( self ) -> None:
		"""Preserve structured history on streamed and subsequent nonstreamed turns."""
		app = self.app
		for mode, prefix in [ ('File Search Stores', 'stores'), ('Google Cloud Buckets', 'bucket') ]:
			app.radio[ 0 ].set_value( mode )
			self.render( )
			app.selectbox( key=prefix + '_model' ).set_value( 'gemini-3.6-flash' )
			if prefix == 'stores':
				app.selectbox( key='stores_store_selector' ).set_value( 'fileSearchStores/reports' )
			app.toggle( key=prefix + '_stream' ).set_value( True )
			self.render( )
			app.chat_input( key=prefix + '_chat_input' ).set_value( 'Question' )
			self.render( )
			self.assertEqual( app.session_state[ prefix + '_input' ], self.history )
			if prefix == 'stores':
				self.assertEqual( self.generate.call_args.kwargs[ 'file_search_store_names' ],
					[ 'fileSearchStores/reports' ] )
			app.toggle( key=prefix + '_stream' ).set_value( False )
			app.chat_input( key=prefix + '_chat_input' ).set_value( 'Follow-up' )
			self.render( )
			self.assertEqual( self.generate.call_args.kwargs[ 'context' ], self.history )
			self.assertEqual( len( app.session_state[ prefix + '_messages' ] ), 4 )
			self.assertIn( 'Messages: Set', self.footer( ) )
			if prefix == 'stores':
				self.assertIn( 'Store: Reports', self.footer( ) )
			app.button( key=prefix + '_clear_messages' ).click( )
			self.render( )
			self.assertEqual( app.session_state[ prefix + '_input' ], [ ] )
			self.assertNotIn( 'Messages: Set', self.footer( ) )
			self.assertIn( 'gemini-3.6-flash', self.footer( ) )

	def test_image_prompt( self ) -> None:
		"""Check prompt retention across a separate submit and button click."""
		app = self.app
		app.radio[ 0 ].set_value( 'Images' )
		self.render( )
		app.selectbox( key='image_mode' ).set_value( 'Generation' )
		self.render( )
		app.selectbox( key='image_model' ).set_value( 'gemini-3.1-flash-image' )
		app.chat_input( key='image_generation_prompt' ).set_value( 'Blue sky' )
		self.render( )
		with patch.object( gemini.Images, 'generate', return_value=Image.new( 'RGB', (16, 16) ) ) as generate:
			next( button for button in app.button if button.label == 'Generate Image' ).click( )
			self.render( )
			self.assertEqual( generate.call_args.kwargs[ 'prompt' ], 'Blue sky' )
		for mode, expected in [ ('Analysis', 'TEXT'), ('Editing', 'IMAGE') ]:
			app.selectbox( key='image_mode' ).set_value( mode )
			self.render( )
			self.assertEqual( app.session_state[ 'image_modality' ], expected )
			self.assertTrue( next( button for button in app.button if button.label == 'Generate Image' ).disabled )

	def test_audio_source( self ) -> None:
		"""Switch from speech synthesis to transcription and verify source cleanup."""
		app = self.app
		app.radio[ 0 ].set_value( 'Audio' )
		self.render( )
		app.selectbox( key='audio_task' ).set_value( 'Text-to-Speech' )
		self.render( )
		self.assertEqual( app.selectbox( key='audio_format' ).value, 'audio/wav' )
		app.selectbox( key='audio_task' ).set_value( 'Transcribe' )
		self.render( )
		data = io.BytesIO( )
		with wave.open( data, 'wb' ) as wav:
			wav.setparams( (1, 2, 16000, 0, 'NONE', '') )
			wav.writeframes( bytes( 3200 ) )
		app.selectbox( key='audio_model' ).set_value( 'gemini-3.6-flash' )
		app.file_uploader( key='audio_uploaded_file' ).upload( 'test.wav', data.getvalue( ), 'audio/wav' )
		self.render( )
		with patch.object( gemini.Transcription, 'transcribe', return_value='Transcript' ) as transcribe:
			app.button( key='audio_uploaded_run' ).click( )
			self.render( )
			self.assertNotIn( 'mime_type', transcribe.call_args.kwargs )
			self.assertFalse( Path( transcribe.call_args.args[ 0 ] ).exists( ) )
			self.assertEqual( app.session_state[ 'audio_output' ], 'Transcript' )

	def test_embedding_windows( self ) -> None:
		"""Verify overlap, token limits and disabling overlap when segmentation is off."""
		app = self.app
		app.radio[ 0 ].set_value( 'Embedding' )
		self.render( )
		app.selectbox( key='embedding_model' ).set_value( 'gemini-embedding-2' )
		app.selectbox( key='embeddings_encoding_format' ).set_value( 'float' )
		app.slider( key='embeddings_chunk_size' ).set_value( 100 )
		self.render( )
		app.slider( key='embeddings_overlap_amount' ).set_value( 50 )
		app.text_area( key='embeddings_input_text' ).set_value( 'start. ' + 'word ' * 240 + 'end.' )
		with patch.object( gemini.Embeddings, 'create', side_effect=lambda **args: [ [ 1.0 ] for item in args[ 'text' ] ] ):
			app.button( key='embedding_set' ).click( )
			self.render( )
		encoding = tiktoken.get_encoding( 'cl100k_base' )
		windows = [ encoding.encode( item ) for item in app.session_state[ 'embeddings_chunks' ] ]
		self.assertEqual( len( windows ), 4 )
		self.assertTrue( all( len( window ) <= 100 for window in windows ) )
		self.assertEqual( windows[ 0 ][ -50: ], windows[ 1 ][ :50 ] )
		app.slider( key='embeddings_chunk_size' ).set_value( 0 )
		self.render( )
		self.assertTrue( app.slider( key='embeddings_overlap_amount' ).disabled )
		self.assertEqual( app.session_state[ 'embeddings_overlap_amount' ], 0 )

	def test_text_schema_and_urls( self ) -> None:
		"""Keep a stored schema from overriding plain text and forward URL limits."""
		app = self.app
		self.assertTrue( app.slider( key='text_top_percent' ).disabled )
		self.assertTrue( app.slider( key='text_temperature' ).disabled )
		app.selectbox( key='text_response_format' ).set_value( 'application/json' )
		self.render( )
		app.text_input( key='text_response_schema' ).set_value( '{"type":"object"}' )
		app.text_input( key='text_urls_input' ).set_value( 'https://example.org; https://example.com' )
		app.slider( key='text_max_urls' ).set_value( 1 )
		app.chat_input[ 0 ].set_value( 'First' )
		self.render( )
		request = self.generate.call_args.kwargs
		self.assertEqual( request[ 'response_schema' ], '{"type":"object"}' )
		self.assertEqual( request[ 'max_urls' ], 1 )
		self.assertEqual( request[ 'urls' ], [ 'https://example.org', 'https://example.com' ] )
		app.selectbox( key='text_response_format' ).set_value( 'text/plain' )
		app.chat_input[ 0 ].set_value( 'Second' )
		self.render( )
		self.assertEqual( self.generate.call_args.kwargs[ 'response_schema' ], '' )

	def test_files_controls( self ) -> None:
		"""Submit supported file parameters and verify local temporary files are removed."""
		app = self.app
		app.radio[ 0 ].set_value( 'Files' )
		self.render( )
		self.assertTrue( app.toggle( key='files_stream' ).disabled )
		self.assertTrue( app.selectbox( key='files_reasoning' ).disabled )
		app.selectbox( key='files_model' ).set_value( 'gemini-3.6-flash' )
		app.text_input( key='files_stops_input' ).set_value( 'STOP, END' )
		app.slider( key='files_temperature' ).set_value( 0.4 )
		app.file_uploader[ 0 ].upload( 'report.txt', b'Content' )
		with patch.object( gemini.Files, 'upload', return_value=Mock( ) ) as upload:
			self.render( )
			with patch.object( gemini.Files, 'search', return_value='Result' ) as search:
				app.chat_input[ 0 ].set_value( 'Summary?' )
				self.render( )
				self.assertEqual( search.call_args.kwargs[ 'stops' ], [ 'STOP', 'END' ] )
				self.assertEqual( search.call_args.kwargs[ 'temperature' ], 0.4 )
				self.assertFalse( Path( search.call_args.kwargs[ 'filepath' ] ).exists( ) )
				self.assertFalse( Path( upload.call_args.args[ 0 ] ).exists( ) )

	def footer( self ) -> str:
		"""Return the rendered status bar for the active workflow."""
		return next( element.value for element in self.app.markdown
			if '<div class="boo-status-bar">' in element.value )

	def test_reset_groups( self ) -> None:
		"""Check that resetting one group preserves neighboring controls and messages."""
		app = self.app
		self.assertIn( gemini.Chat( ).model, self.footer( ) )
		app.toggle( key='text_stream' ).set_value( True )
		app.toggle( key='text_google_grounding' ).set_value( True )
		app.text_input( key='text_stops_input' ).set_value( 'END' )
		self.render( )
		self.assertIn( 'Stream: On', self.footer( ) )
		self.assertNotIn( 'Temp:', self.footer( ) )
		app.button( key='reset_text_response' ).click( )
		self.render( )
		self.assertFalse( app.toggle( key='text_stream' ).value )
		self.assertFalse( app.text_input( key='text_stops_input' ).value )
		self.assertIn( 'Google Search: On', self.footer( ) )
		app.radio[ 0 ].set_value( 'Files' )
		self.render( )
		app.text_input( key='files_stops_input' ).set_value( 'STOP' )
		app.slider( key='files_temperature' ).set_value( 0.5 )
		app.session_state[ 'files_messages' ] = [ { 'role': 'user', 'content': 'Example' } ]
		app.session_state[ 'last_answer' ] = 'Unrelated answer'
		self.render( )
		app.button( key='reset_files_response' ).click( )
		self.render( )
		self.assertFalse( app.text_input( key='files_stops_input' ).value )
		self.assertIn( 'Temp: 0.5', self.footer( ) )
		self.assertIn( 'Messages: Set', self.footer( ) )
		app.button( key='files_clear_messages' ).click( )
		self.render( )
		self.assertEqual( app.session_state[ 'files_messages' ], [ ] )
		self.assertEqual( app.session_state[ 'last_answer' ], 'Unrelated answer' )

	def test_embedding_reset( self ) -> None:
		"""Ensure configuration reset removes stale vectors and the input indicator."""
		app = self.app
		app.radio[ 0 ].set_value( 'Embedding' )
		self.render( )
		app.slider( key='embeddings_chunk_size' ).set_value( 500 )
		app.text_area( key='embeddings_input_text' ).set_value( 'Example' )
		app.session_state[ 'embeddings' ] = [ [ 1.0, 2.0 ] ]
		self.render( )
		self.assertIn( 'Input: Set', self.footer( ) )
		self.assertIn( 'Chunk: 500', self.footer( ) )
		app.button( key='embedding_reset' ).click( )
		self.render( )
		self.assertNotIn( 'Input: Set', self.footer( ) )
		self.assertNotIn( 'Chunk: 500', self.footer( ) )
		self.assertNotIn( 'embeddings_df', app.session_state )
		self.assertNotIn( 'embeddings', app.session_state )

	def test_document_reset( self ) -> None:
		"""Reset document settings independently of the active upload."""
		app = self.app
		app.radio[ 0 ].set_value( 'Document Q&A' )
		self.render( )
		app.file_uploader[ 0 ].upload( 'report.txt', b'Local report' )
		app.selectbox( key='docqna_model' ).set_value( 'gemini-3.6-flash' )
		app.text_input( key='docqna_stops' ).set_value( 'END' )
		app.toggle( key='docqna_stream' ).set_value( True )
		self.render( )
		self.assertIn( 'Document: Loaded', self.footer( ) )
		app.button( key='docqna_response_reset' ).click( )
		self.render( )
		self.assertFalse( app.text_input( key='docqna_stops' ).value )
		self.assertNotIn( 'Stream: On', self.footer( ) )
		self.assertIn( 'gemini-3.6-flash', self.footer( ) )
		app.button( key='docqna_model_reset' ).click( )
		self.render( )
		self.assertNotIn( 'Model:', self.footer( ) )
		self.assertIn( 'Document: Loaded', self.footer( ) )

	def test_utility_modes( self ) -> None:
		"""Exercise prompt creation on the temporary database and open both data modes."""
		app = self.app
		app.radio[ 0 ].set_value( 'Prompt Engineering' )
		self.render( )
		app.text_input( key='pe_title' ).set_value( 'Test prompt' )
		app.text_input( key='pe_name' ).set_value( 'Jeni test prompt' )
		app.text_input( key='pe_category' ).set_value( 'Test' )
		app.text_area( key='pe_text' ).set_value( 'Test instructions' )
		app.button( key='pe_save' ).click( )
		self.render( )
		self.assertFalse( app.text_input( key='pe_title' ).value )
		for mode in ( 'Data Export', 'Data Management' ):
			app.sidebar.radio[ 0 ].set_value( mode )
			self.render( )
			self.assertIn( mode, self.footer( ) )
			self.assertNotIn( 'Model:', self.footer( ) )

	def test_request_after_reset( self ) -> None:
		"""Validate actual Chat request payloads on either side of a response reset."""
		app = self.app
		client = gemini.genai.Client.return_value
		client.interactions.create.return_value = gemini.interactions.Interaction(
			status='completed', id='offline', steps=[ { 'type': 'model_output',
				'content': [ { 'type': 'text', 'text': 'Answer' } ] } ] )
		self.enterContext( patch.object( gemini.Chat, 'get_structured_history', self.get_history ) )
		with patch.object( gemini.Chat, 'generate_text', self.generate_text ):
			app.slider( key='text_max_tokens' ).set_value( 1000 )
			app.text_input( key='text_stops_input' ).set_value( 'END' )
			app.chat_input[ 0 ].set_value( 'First question' )
			self.render( )
			request = client.interactions.create.call_args.kwargs
			gemini.interactions.CreateModelInteraction.model_validate( request )
			self.assertEqual( request[ 'generation_config' ],
				{ 'max_output_tokens': 1000, 'stop_sequences': [ 'END' ] } )
			self.assertIn( request[ 'model' ], self.footer( ) )
			app.button( key='reset_text_response' ).click( )
			self.render( )
			app.chat_input[ 0 ].set_value( 'Second question' )
			self.render( )
			request = client.interactions.create.call_args.kwargs
			gemini.interactions.CreateModelInteraction.model_validate( request )
			self.assertEqual( client.interactions.create.call_count, 2 )
			self.assertEqual( len( request[ 'input' ] ), 3 )
			self.assertNotIn( 'generation_config', request )
			self.assertNotIn( 'Max Tokens:', self.footer( ) )

	def test_media_resets( self ) -> None:
		"""Clear pending image input and audio output while preserving unrelated settings."""
		app = self.app
		app.sidebar.radio[ 0 ].set_value( 'Images' )
		self.render( )
		app.selectbox( key='image_mode' ).set_value( 'Generation' )
		self.render( )
		app.chat_input( key='image_generation_prompt' ).set_value( 'Pending prompt' )
		self.render( )
		self.assertIn( 'Mode: Generation', self.footer( ) )
		self.assertNotIn( 'Top-P:', self.footer( ) )
		app.button( key='image_model_reset' ).click( )
		self.render( )
		self.assertNotIn( 'image_generation_pending', app.session_state )
		self.assertNotIn( 'Mode: Generation', self.footer( ) )
		app.sidebar.radio[ 0 ].set_value( 'Audio' )
		self.render( )
		app.selectbox( key='audio_task' ).set_value( 'Text-to-Speech' )
		self.render( )
		app.toggle( key='audio_loop' ).set_value( True )
		app.text_area( key='audio_tts_prompt' ).set_value( 'Pending speech' )
		self.render( )
		app.button( key='audio_clear_messages' ).click( )
		self.render( )
		self.assertFalse( app.text_area( key='audio_tts_prompt' ).value )
		self.assertIn( 'Loop: On', self.footer( ) )
		app.button( key='audio_response_reset' ).click( )
		self.render( )
		self.assertNotIn( 'Loop: On', self.footer( ) )
		self.assertIn( 'Format: audio/wav', self.footer( ) )
