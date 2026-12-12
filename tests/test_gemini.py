"""Offline regression checks for Jeni's Gemini and Cloud Storage contracts."""

import base64
import io
import tempfile
import unittest
import wave
from pathlib import Path
from unittest.mock import patch, Mock

from google.genai import interactions, types
import gemini


class GeminiTests( unittest.TestCase ):
	"""Exercise provider boundaries without live credentials or cloud mutations.

	Attributes:
		client (Mock): Isolated SDK client for each test.
	"""

	client: Mock

	def setUp( self ) -> None:
		"""Isolate SDK transports, credentials and exception logging for each case."""
		self.enterContext( patch.object( gemini.cfg, 'GEMINI_API_KEY', 'offline' ) )
		self.enterContext( patch.object( gemini, 'Logger' ) )
		self.client = self.enterContext( patch.object( gemini.genai, 'Client' ) ).return_value

	def test_document_vectors( self ) -> None:
		"""Keep independent inputs in order and omit legacy fields on Embedding 2."""
		chunks = [ 'first', 'second' ]
		values = [ [ 1.0 ] * 768, [ 2.0 ] * 768 ]
		self.client.models.embed_content.return_value = types.EmbedContentResponse(
			embeddings=[ types.ContentEmbedding( values=row ) for row in values ] )
		result = gemini.Embeddings( ).create( chunks, dimensions=768, task_type='RETRIEVAL_DOCUMENT' )
		request = self.client.models.embed_content.call_args.kwargs
		self.assertEqual( result, values )
		self.assertEqual( [ c.parts[ 0 ].text for c in request[ 'contents' ] ],
			[ 'title: none | text: first', 'title: none | text: second' ] )
		self.assertEqual( request[ 'config' ].model_dump( exclude_none=True ), { 'output_dimensionality': 768 } )
		self.assertEqual( chunks, [ 'first', 'second' ] )

	def test_legacy_vector( self ) -> None:
		"""Preserve the single-string result and Embedding 001 task configuration."""
		values = [ 0.5 ] * 3072
		self.client.models.embed_content.return_value = types.EmbedContentResponse(
			embeddings=[ types.ContentEmbedding( values=values ) ] )
		result = gemini.Embeddings( ).create( 'item', 'gemini-embedding-001', task_type='RETRIEVAL_DOCUMENT', title='One' )
		config = self.client.models.embed_content.call_args.kwargs[ 'config' ]
		self.assertEqual( result, values )
		self.assertEqual( config.title, 'One' )
		self.assertEqual( config.task_type, 'RETRIEVAL_DOCUMENT' )

	def test_vector_integrity( self ) -> None:
		"""Reject invalid chunks, aggregate responses and dimension mismatches."""
		embedding = gemini.Embeddings( )
		for dimensions in ( -1, True, 1, 127, 3073, 1.5 ):
			self.assertRaises( gemini.Error, embedding.create, 'item', dimensions=dimensions )
		self.assertRaises( gemini.Error, embedding.create, [ 'valid', ' ' ] )
		self.client.models.embed_content.assert_not_called( )
		self.client.models.embed_content.return_value = types.EmbedContentResponse(
			embeddings=[ types.ContentEmbedding( values=[ 1.0 ] * 768 ) ] )
		self.assertRaises( gemini.Error, embedding.create, [ 'a', 'b' ], dimensions=768 )
		self.assertRaises( gemini.Error, embedding.create, 'a', dimensions=1536 )

	def test_audio_container( self ) -> None:
		"""Pass WAV through unchanged and wrap only raw PCM."""
		tts = gemini.TTS( )
		raw = bytes( 480 )
		wav = tts.to_wave_bytes( raw )
		for mime, data in ( ( 'audio/wav', wav ), ( 'audio/l16', raw ) ):
			self.client.interactions.create.return_value.output_audio = interactions.AudioContent(
				type='audio', data=base64.b64encode( data ).decode( 'ascii' ), mime_type=mime )
			result = tts.create_speech( 'Hello' )
			self.assertEqual( result, wav )
			with wave.open( io.BytesIO( result ) ) as audio:
				self.assertEqual( audio.getnframes( ), 240 )
		self.assertRaises( gemini.Error, tts.create_speech, 'Hello', voice='Unknown' )

	def test_stream_history( self ) -> None:
		"""Retain tool responses, thought signatures, annotations and callback text."""
		events = [
			interactions.StepStart( index=0, step={ 'type': 'thought' } ),
			interactions.StepDelta( index=0, delta={ 'type': 'thought_signature', 'signature': 'YWJj' } ),
			interactions.StepStart( index=1, step={ 'type': 'google_search_result', 'call_id': 'a', 'result': [ ] } ),
			interactions.StepDelta( index=1, delta={ 'type': 'google_search_result', 'result': [ { 'search_suggestions': '<div>Search</div>' } ] } ),
			interactions.StepStart( index=2, step={ 'type': 'model_output', 'content': [ ] } ),
			interactions.StepDelta( index=2, delta={ 'type': 'text', 'text': 'Answer' } ),
			interactions.StepDelta( index=2, delta={ 'type': 'text_annotation_delta', 'annotations': [
				{ 'type': 'url_citation', 'url': 'https://example.org', 'title': 'Source' } ] } ),
			interactions.InteractionCompletedEvent( interaction={ 'status': 'completed', 'id': 'abc' } ) ]
		self.client.interactions.create.return_value = iter( events )
		chat = gemini.Chat( )
		chunks = [ ]
		result = chat.generate_text( 'Question', 'gemini-3.6-flash', stream=True, stream_handler=chunks.append,
			tools=[ 'google_search' ], safety_profile='BLOCK_ONLY_HIGH' )
		self.assertEqual( chunks, [ result ] )
		self.assertEqual( chat.get_structured_history( )[ -3 ][ 'signature' ], 'YWJj' )
		self.assertEqual( chat.get_grounding_sources( )[ -1 ][ 'url' ], 'https://example.org' )
		self.assertEqual( len( chat.get_grounding_sources( ) ), 2 )
		self.assertEqual( chat.request[ 'safety_settings' ][ 0 ][ 'threshold' ], 'block_only_high' )
		self.assertFalse( chat.request[ 'store' ] )
		self.client.interactions.create.return_value = iter( events[ :-1 ] )
		self.assertRaises( gemini.Error, chat.generate_text, 'Question', 'gemini-3.6-flash', stream=True )

	def test_store_ingestion( self ) -> None:
		"""Wait for indexing and return the selected store's document identifier."""
		search = gemini.FileSearch( )
		store = 'fileSearchStores/example'
		document = store + '/documents/doc'
		with tempfile.TemporaryDirectory( ) as directory:
			path = Path( directory ) / 'input.txt'
			path.write_text( 'document' )
			upload = self.client.file_search_stores.upload_to_file_search_store
			upload.return_value.done = False
			self.client.operations.get.return_value = types.UploadToFileSearchStoreOperation(
				done=True, response=types.UploadToFileSearchStoreResponse( document_name=document ) )
			with patch.object( gemini.time, 'sleep' ):
				self.assertEqual( search.upload( str( path ), store ), document )
			self.assertEqual( upload.call_args.kwargs[ 'file_search_store_name' ], store )
			upload.return_value.done = True
			upload.return_value.error = { 'message': 'failed' }
			self.assertRaises( gemini.Error, search.upload, str( path ), store )

	def test_cloud_scope( self ) -> None:
		"""Reject object prefixes for bucket deletion and never force removal."""
		with patch.object( gemini.storage, 'Client' ) as factory:
			cloud = gemini.CloudBuckets( )
			self.assertRaises( gemini.Error, cloud.delete_bucket, 'bucket/prefix' )
			factory.assert_not_called( )
			cloud.delete_bucket( 'bucket' )
			factory.return_value.bucket.return_value.delete.assert_called_once_with( force=False )

	def test_file_listing( self ) -> None:
		"""List uploaded Gemini files independently of legacy object listings."""
		self.client.files.list.return_value = [ types.File( name='files/one' ) ]
		files = gemini.Files( )
		self.assertEqual( files.list_files( )[ 0 ].name, 'files/one' )
		self.assertEqual( files.file_options, [ 'files/one' ] )

	def test_image_limits( self ) -> None:
		"""Restrict Lite output size and aspect ratios before provider dispatch."""
		images = gemini.Images( 'gemini-3.1-flash-lite-image' )
		self.assertEqual( images.size_options, [ '1K' ] )
		self.assertNotIn( '1:8', images.aspect_options )
		self.assertRaises( gemini.Error, images.generate, 'Scene', model=images.model, resolution='4K' )
		self.client.interactions.create.assert_not_called( )

	def test_image_format( self ) -> None:
		"""Accept the UI's uppercase mode and validate the actual SDK format."""
		images = gemini.Images( 'gemini-3.1-flash-lite-image' )
		result = images.build_response_format( 'IMAGE', aspect='16:9', resolution='1K' )
		self.assertEqual( interactions.ImageResponseFormat.model_validate( result ).image_size, '1K' )
		self.assertRaises( gemini.Error, images.build_response_format, 'IMAGE', resolution='4K' )

	def test_unary_request( self ) -> None:
		"""Validate a structured text request against the SDK's request model."""
		self.client.interactions.create.return_value = interactions.Interaction( status='completed', id='one',
			steps=[ { 'type': 'model_output', 'content': [ { 'type': 'text', 'text': '{}' } ] } ] )
		chat = gemini.Chat( )
		self.assertEqual( chat.generate_text( 'Return JSON', chat.model, response_schema={ 'type': 'object' } ), '{}' )
		request = interactions.CreateModelInteraction.model_validate( chat.request )
		self.assertFalse( request.store )
		self.assertEqual( len( chat.get_structured_history( ) ), 2 )
		self.assertRaises( gemini.Error, chat.generate_text, 'Question', chat.model, tools=[ 'file_search' ] )

	def test_audio_upload_cleanup( self ) -> None:
		"""Release temporary uploads on success and failure for both audio paths."""
		self.client.files.upload.return_value = types.File( name='files/audio', state='ACTIVE',
			uri='https://example.org/audio', mime_type='audio/wav' )
		self.client.interactions.create.return_value.output_text = 'Speech'
		for provider in ( gemini.Transcription( ), gemini.Translation( ) ):
			self.assertEqual( provider.normalize_mime_type( 'a.wav' ), 'audio/wav' )
			self.assertRaises( gemini.Error, provider.normalize_mime_type, 'a.pdf' )
		self.assertEqual( gemini.Transcription( ).transcribe( 'a.wav' ), 'Speech' )
		self.client.interactions.create.side_effect = RuntimeError( 'Provider failure' )
		self.assertRaises( gemini.Error, gemini.Translation( ).translate, 'a.wav', 'French' )
		self.assertEqual( self.client.files.delete.call_count, 2 )
		self.client.files.delete.assert_called_with( name='files/audio' )

	def test_document_blocks( self ) -> None:
		"""Use a text block for text and an image block for image input."""
		with tempfile.TemporaryDirectory( ) as directory:
			files = gemini.Files( )
			path = Path( directory ) / 'sample.txt'
			path.write_text( 'Hello' )
			self.assertEqual( files.build_document_block( str( path ) ), { 'type': 'text', 'text': 'Hello' } )
			image = path.with_suffix( '.png' )
			gemini.PIL.Image.new( 'RGB', ( 2, 2 ) ).save( image )
			self.assertEqual( files.build_document_block( str( image ) )[ 'type' ], 'image' )

	def test_sampling_boundaries( self ) -> None:
		"""Reject invalid numeric controls consistently before making provider requests."""
		for provider in (gemini.Chat( ), gemini.Images( ), gemini.Files( ), gemini.Transcription( ), gemini.Translation( )):
			with self.subTest( provider=type( provider ).__name__ ):
				build = provider.build_generation_config
				self.assertEqual( build( temperature=0, top_p=1, max_tokens=0 ), { 'temperature': 0, 'top_p': 1 } )
				for value in (True, -1, 2.1, float( 'nan' ), float( 'inf' ), '1'):
					self.assertRaises( gemini.Error, build, temperature=value )
				for value in (False, -1, 1.1):
					self.assertRaises( gemini.Error, build, top_p=value )
				for value in (False, -1, 1.5):
					self.assertRaises( gemini.Error, build, max_tokens=value )
		self.assertRaises( gemini.Error, gemini.TTS( ).build_generation_config, 'Kore', max_tokens=-1 )
		self.assertRaises( gemini.Error, gemini.CloudBuckets( ).web_search, 'Question', max_tokens=-1 )
		self.client.interactions.create.assert_not_called( )

	def test_literal_stops( self ) -> None:
		"""Preserve significant whitespace and reject malformed stop lists."""
		for provider in (gemini.Chat( ), gemini.Files( )):
			stops = [ '\n\n', ' END ' ]
			config = provider.build_generation_config( stops=stops )
			self.assertEqual( config[ 'stop_sequences' ], stops )
			for invalid in ('stop', [ '' ], [ None ], [ 1 ]):
				self.assertRaises( gemini.Error, provider.build_generation_config, stops=invalid )

	def test_context_contract( self ) -> None:
		"""Keep native steps and text intact while rejecting malformed legacy messages."""
		chat = gemini.Chat( )
		step = { 'type': 'model_output', 'content': [ { 'type': 'text', 'text': 'Answer' } ] }
		history = chat.normalize_context( [ { 'role': 'user', 'content': [ '  A', 'B  ' ] }, step ] )
		self.assertEqual( history[ 0 ][ 'content' ][ 0 ][ 'text' ], '  A\nB  ' )
		self.assertEqual( history[ 1 ], step )
		for message in (None, { 'role': 'unknown', 'content': 'Hello' }, { 'role': 'user', 'content': [ 1 ] }):
			self.assertRaises( gemini.Error, chat.normalize_context, [ message ] )

	def test_capability_queries( self ) -> None:
		"""Inspect a different model without overwriting the active selection."""
		images = gemini.Images( )
		chat = gemini.Chat( )
		selected = images.model, chat.model
		images.supports_image_size( 'gemini-3-pro-image' )
		images.supports_search_grounding( 'gemini-3-pro-image' )
		images.supports_image_search( 'gemini-3-pro-image' )
		chat.get_supported_tools( 'gemini-3.6-flash' )
		self.assertEqual( (images.model, chat.model), selected )
		self.assertRaises( gemini.Error, chat.generate_text_stream )
		self.client.interactions.create.assert_not_called( )

	def test_resource_and_flag_validation( self ) -> None:
		"""Reject invalid resource names, display names and flags before SDK calls."""
		files = gemini.Files( )
		stores = gemini.FileSearch( )
		for provider in (files, stores):
			self.assertRaises( gemini.Error, provider.retrieve, 'invalid' )
			self.assertRaises( gemini.Error, provider.delete, 'invalid' )
		self.assertRaises( gemini.Error, files.upload, 'document.txt', name=1 )
		self.assertRaises( gemini.Error, gemini.Chat( ).generate_text, 'Hello', 'gemini-3.6-flash', frequency=False )
		self.assertRaises( gemini.Error, gemini.Images( ).build_grounding_tools, grounded=1 )
		self.assertFalse( self.client.mock_calls )
