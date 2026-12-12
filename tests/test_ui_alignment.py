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
		self.history = [ { 'type': 'model_output', 'content': [ ] } ]
		self.enterContext( patch.object( gemini.Chat, 'get_structured_history', return_value=self.history ) )
		self.enterContext( patch.object( gemini.Chat, 'get_grounding_sources', return_value=[ ] ) )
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
