"""Gemini provider wrappers for the Jeni Streamlit application.

Assembly: Jeni
File: gemini.py
Author: Terry Eppler
Modified: 2026-12-12

Purpose:
    Provides application-facing wrapper classes for Gemini text generation, image generation
    and analysis, embeddings, transcription, translation, text-to-speech, Gemini file
    operations, file-search stores, and Google Cloud Storage bucket workflows.

    The module centralizes provider request construction, option lists, response extraction,
    and error logging so the Streamlit application can call stable Python interfaces instead
    of provider-specific SDK objects directly.

Classes:
    Gemini: Shared base class for Gemini wrapper configuration and runtime state.
    Chat: Text-generation wrapper for Gemini chat and grounding workflows.
    Images: Image generation, analysis, and editing wrapper.
    Embeddings: Text embedding wrapper.
    TTS: Text-to-speech wrapper.
    Transcription: Audio transcription wrapper.
    Translation: Audio translation wrapper.
    Files: Gemini file and document workflow wrapper.
    FileSearch: Gemini file-search store wrapper.
    CloudBuckets: Google Cloud Storage bucket wrapper.

Copyright:
    Copyright © 2026 Terry Eppler.

License:
    Permission is hereby granted, free of charge, to any person obtaining a copy of this
    software and associated documentation files to use, copy, modify, merge, publish,
    distribute, sublicense, and/or sell copies of the software, subject to inclusion of
    the copyright notice and permission notice in substantial portions of the software.

Contact:
    Terry Eppler, terryeppler@gmail.com or eppler.terry@epa.gov.
"""
from __future__ import annotations
import base64
import io
import json
import wave
import time
import math
from xml.etree import ElementTree
from zipfile import ZipFile
import mimetypes
from pydantic import BaseModel
import re
import PIL.Image
from typing import Any, Callable, Dict, List, Optional, Union, Set, Tuple
from pathlib import Path
from urllib.parse import urlsplit
from google.cloud.storage.blob import Blob
from google import genai
from google.cloud import storage
from google.genai import interactions, types
from google.genai.types import (Part, GenerateContentConfig, ImageConfig, FunctionCallingConfig,
	GenerateImagesConfig, ThinkingConfig, EmbedContentConfig, Content, HttpOptions,
	FileSearchStore, File, EmbedContentResponse)

if __package__:
	from . import config as cfg
	from .boogr import Error, Logger
else:
	import config as cfg
	from boogr import Error, Logger

def throw_if( name: str, value: object ) -> None:
	"""Validate a required argument.

	Purpose:
		Check required values and their argument types while preserving zero and False.

	Args:
		name (str): Argument name.
		value (object): Supplied argument.

	Returns:
		None: The argument is unchanged.

	Raises:
		ValueError: The argument is missing, blank or empty.
		TypeError: The argument has an incompatible type.
	"""
	if value is None:
		raise ValueError( f'{name} is required.' )
	if isinstance( value, str ) and ( not value or ( name != 'stop sequence' and not value.strip( ) ) ):
		raise ValueError( f'{name} cannot be empty.' )
	if isinstance( value, (list, tuple, dict, set, bytes) ) and not value:
		raise ValueError( f'{name} cannot be empty.' )

	if name in ( 'api_key', 'bucket', 'chunk', 'content', 'default_type', 'file_id', 'file_uri', 'filepath',
		'image_path', 'instruct', 'message text', 'model', 'name', 'path', 'prompt', 'speech text',
		'stop sequence', 'store_id', 'target_language', 'tool_type', 'type', 'url', 'voice' ):
		expected = str
	elif name == 'provider':
		expected = ( Transcription, Translation )
	elif name in ( 'end_time', 'speed', 'start_time', 'temperature', 'top_p' ):
		expected = ( int, float )
	elif name in ( 'channels', 'max_tokens', 'max_urls', 'number', 'rate', 'sample_width' ):
		expected = int
	elif name in ( 'message', 'request', 'source' ):
		expected = dict
	elif name in ( 'message content', 'text' ):
		expected = ( str, list )
	elif name in ( 'force', 'grounded', 'image_only', 'image_search', 'stream' ):
		expected = bool
	elif name == 'pcm_data':
		expected = bytes
	elif name == 'filepaths':
		expected = list
	else:
		return
	if not isinstance( value, expected ):
		raise TypeError( f'Invalid type for {name}. Expected {expected}.' )
	if name in ( 'text', 'message content' ) and isinstance( value, list ):
		for item in value:
			throw_if( 'chunk' if name == 'text' else 'message text', item )

def encode_image( image_path: str ) -> str:
	"""Encode a local image file as base64 text.

	Purpose:
		Reads a local image file and converts its binary content into a base64-encoded string.
		This supports workflows that need inline image data instead of a file handle or URI.

	Args:
		image_path (str): Path to the local image file.

	Returns:
		str: Base64-encoded image content.

	Raises:
		Error: The path is invalid or the image cannot be read.
	"""
	try:
		throw_if( 'image_path', image_path )
		if image_path != image_path.strip( ):
			raise ValueError( 'image_path contains surrounding whitespace.' )
		with open( image_path, 'rb' ) as image_file:
			return base64.b64encode( image_file.read( ) ).decode( 'utf-8' )
	except Exception as e:
		if isinstance( e, Error ):
			raise
		exception = Error( e )
		exception.module = 'gemini'
		exception.cause = 'encode_image'
		exception.method = 'encode_image( image_path: str ) -> str'
		Logger( ).write( exception )
		raise exception

def execute_audio_interaction( provider: Union[ Transcription, Translation ] ) -> None:
	"""Execute a prepared audio request.

	Purpose:
		Upload audio, wait for processing and release the temporary file on exit.

	Args:
		provider (Union[Transcription, Translation]): Configured audio wrapper.

	Returns:
		None: Stores the response on the wrapper.

	Raises:
		Error: The provider or its request is invalid.
	"""
	try:
		throw_if( 'provider', provider )
		provider.client = genai.Client( vertexai=False, api_key=provider.api_key, http_options=provider.http_options )
		provider.uploaded_file = provider.client.files.upload( file=provider.file_path, config={ 'mime_type': provider.mime_type } )
		try:
			deadline = time.monotonic( ) + 120
			while provider.uploaded_file.state == types.FileState.PROCESSING:
				if time.monotonic( ) >= deadline:
					raise TimeoutError( 'Audio processing timed out.' )
				time.sleep( 2 )
				provider.uploaded_file = provider.client.files.get( name=provider.uploaded_file.name )
			if provider.uploaded_file.state != types.FileState.ACTIVE:
				raise ValueError( 'Audio processing failed.' )
			file_uri = provider.uploaded_file.uri
			throw_if( 'file_uri', file_uri )
			if file_uri != file_uri.strip( ):
				raise ValueError( 'file_uri contains surrounding whitespace.' )
			provider.file_uri = file_uri
			provider.uploaded_mime_type = provider.uploaded_file.mime_type or provider.mime_type

			provider.request = { 'model': provider.model,
				'input': [ { 'type': 'text', 'text': provider.prompt, },
					{ 'type': 'audio', 'uri': provider.file_uri,
						'mime_type': provider.uploaded_mime_type, }, ],
				'response_format': { 'type': 'text', }, 'store': False, }
			if provider.instructions:
				provider.request[ 'system_instruction' ] = provider.instructions

			if provider.generation_config:
				provider.request[ 'generation_config' ] = provider.generation_config

			provider.interaction = provider.client.interactions.create( **provider.request )
			provider.response = provider.interaction
			provider.content_response = provider.interaction
		finally:
			try:
				provider.client.files.delete( name=provider.uploaded_file.name )
			except Exception as cleanup_error:
				exception = Error( cleanup_error )
				exception.module = 'gemini'
				exception.cause = type( provider ).__name__
				exception.method = 'execute_audio_interaction( provider: Union[ Transcription, Translation ] ) -> None [cleanup]'
				Logger( ).write( exception )
	except Exception as e:
		if isinstance( e, Error ):
			raise
		exception = Error( e )
		exception.module = 'gemini'
		exception.cause = type( provider ).__name__
		exception.method = 'execute_audio_interaction( provider: Union[ Transcription, Translation ] ) -> None'
		Logger( ).write( exception )
		raise exception

class Gemini( ):
	"""Shared configuration state for Gemini provider wrappers.

	Purpose:
		Initializes the API credentials, model parameters, generation settings, response
		configuration, and tool selections shared by the specialized Gemini wrapper classes.
		The base class performs no provider requests and contains no workflow-specific processing.

	Attributes:
		api_key (Optional[str]): Developer API credential resolved for this instance.
		google_api_key (Optional[str]): Google API key loaded from application configuration.
		gemini_api_key (Optional[str]): Gemini API key loaded from application configuration.
		model (Optional[str]): Active Gemini model identifier.
		api_version (Optional[str]): API version selected by a specialized wrapper.
		temperature (Optional[float]): Sampling temperature from 0 to 2.
		top_p (Optional[float]): Top-p sampling value from 0 to 1.
		top_k (Optional[int]): Reserved for compatibility. Set to zero for Interactions.
		candidate_count (Optional[int]): Requested candidate count.
		frequency_penalty (Optional[float]): Frequency-penalty value.
		presence_penalty (Optional[float]): Presence-penalty value.
		max_tokens (Optional[int]): Nonnegative output-token limit. Zero omits the limit.
		instructions (Optional[str]): System instruction text.
		prompt (Optional[str]): Active user prompt.
		response_format (Optional[str]): Requested response format.
		number (Optional[int]): Requested number of generated results.
		response_modalities (List[str]): Requested response modalities.
		stops (List[str]): Nonempty literal stop strings, including whitespace.
		domains (List[str]): Domain restrictions used by supported search workflows.
		tools (List[str]): Selected provider tools.
		tool_choice (Optional[str]): Tool-selection behavior.
		content_response (Optional[interactions.Interaction]): Latest content response.
		image_response (Optional[interactions.Interaction]): Latest image-generation response.
		content_config (Optional[GenerateContentConfig]): Content-generation configuration.
		function_config (Optional[FunctionCallingConfig]): Function-calling configuration.
		thought_config (Optional[ThinkingConfig]): Thinking configuration.
		genimg_config (Optional[GenerateImagesConfig]): Image-generation configuration.
		image_config (Optional[ImageConfig]): Image-output configuration.
		tool_config (Optional[List[types.Tool]]): Provider tool configuration.
	"""

	api_key: Optional[ str ]
	google_api_key: Optional[ str ]
	gemini_api_key: Optional[ str ]
	model: Optional[ str ]
	api_version: Optional[ str ]
	temperature: Optional[ float ]
	top_p: Optional[ float ]
	top_k: Optional[ int ]
	candidate_count: Optional[ int ]
	frequency_penalty: Optional[ float ]
	presence_penalty: Optional[ float ]
	max_tokens: Optional[ int ]
	instructions: Optional[ str ]
	prompt: Optional[ str ]
	response_format: Optional[ str ]
	number: Optional[ int ]
	response_modalities: List[ str ]
	stops: List[ str ]
	domains: List[ str ]
	tools: List[ str ]
	tool_choice: Optional[ str ]
	content_response: Optional[ interactions.Interaction ]
	image_response: Optional[ interactions.Interaction ]
	content_config: Optional[ GenerateContentConfig ]
	function_config: Optional[ FunctionCallingConfig ]
	thought_config: Optional[ ThinkingConfig ]
	genimg_config: Optional[ GenerateImagesConfig ]
	image_config: Optional[ ImageConfig ]
	tool_config: Optional[ List[ types.Tool ] ]

	def __init__( self ) -> None:
		"""Initialize shared Gemini wrapper state.

		Purpose:
			Initializes common credentials, model parameters, request configuration, tool
			selections, and response placeholders used by the specialized Gemini wrappers. The
			constructor performs local state assignment only.

		Returns:
			None: This method initializes object state through side effects.
		"""
		self.google_api_key = cfg.GOOGLE_API_KEY
		self.gemini_api_key = cfg.SESSION_GEMINI_KEY.get( ) or cfg.GEMINI_API_KEY
		self.api_key = self.gemini_api_key or self.google_api_key
		self.model = None
		self.api_version = None
		self.temperature = None
		self.top_p = None
		self.top_k = None
		self.candidate_count = None
		self.frequency_penalty = None
		self.presence_penalty = None
		self.max_tokens = None
		self.instructions = None
		self.prompt = None
		self.response_format = None
		self.number = None
		self.response_modalities = [ ]
		self.stops = [ ]
		self.domains = [ ]
		self.tools = [ ]
		self.tool_choice = None
		self.content_response = None
		self.image_response = None
		self.content_config = None
		self.function_config = None
		self.thought_config = None
		self.genimg_config = None
		self.image_config = None
		self.tool_config = None

	def __dir__( self ) -> List[ str ]:
		"""List provider members available for inspection.

		Purpose:
			Expose public inherited operations and initialized attributes.

		Returns:
			List[str]: Names visible on the current provider.
		"""
		return sorted( name for name in super( ).__dir__( ) if not name.startswith( '_' ) )

	def sampling_config( self ) -> Dict[ str, Any ]:
		"""Build shared sampling settings.

		Purpose:
			Validate the stored sampling controls and retain literal stop sequences.

		Returns:
			Dict[str, Any]: Supported settings with a zero token limit omitted.

		Raises:
			Error: A sampling control is invalid.
		"""
		try:
			config = { }
			if self.temperature is not None:
				throw_if( 'temperature', self.temperature )
				if isinstance( self.temperature, bool ) or (isinstance( self.temperature, float ) and not math.isfinite( self.temperature )):
					raise ValueError( 'temperature must be a finite number.' )
				if self.temperature < 0:
					raise ValueError( 'temperature must be at least 0.' )
				if self.temperature > 2:
					raise ValueError( 'temperature cannot exceed 2.' )
				config[ 'temperature' ] = self.temperature
			if self.top_p is not None:
				throw_if( 'top_p', self.top_p )
				if isinstance( self.top_p, bool ) or (isinstance( self.top_p, float ) and not math.isfinite( self.top_p )):
					raise ValueError( 'top_p must be a finite number.' )
				if self.top_p < 0:
					raise ValueError( 'top_p must be at least 0.' )
				if self.top_p > 1:
					raise ValueError( 'top_p cannot exceed 1.' )
				config[ 'top_p' ] = self.top_p
			if self.max_tokens is not None:
				throw_if( 'max_tokens', self.max_tokens )
				if isinstance( self.max_tokens, bool ):
					raise ValueError( 'max_tokens must be a finite number.' )
				if self.max_tokens < 0:
					raise ValueError( 'max_tokens must be at least 0.' )
				if self.max_tokens:
					config[ 'max_output_tokens' ] = self.max_tokens
			if not isinstance( self.stops, list ):
				raise TypeError( 'Expected a list for stops.' )
			if self.stops:
				for sequence in self.stops:
					throw_if( 'stop sequence', sequence )
				config[ 'stop_sequences' ] = self.stops.copy( )
			return config
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = type( self ).__name__
			exception.method = 'sampling_config( self ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception

class Chat( Gemini ):
	"""Provides conversational text generation using the Gemini Interactions API.

	Purpose:
		Manage conversational input, model configuration, structured output,
		grounding, tool selection, streaming, and response processing.

	Args:
		model (str): Gemini model identifier.

	Returns:
		Chat: Initialized conversational interface.
	"""
	input_schema: Optional[ Union[ str, Dict[ str, Any ] ] ]
	input_context: Optional[ List[ Dict[ str, Any ] ] ]
	input_urls: Optional[ List[ str ] ]
	checked_model: Optional[ str ]
	value: Any
	source: Optional[ Dict[ str, Any ] ]
	default_type: Optional[ str ]
	source_interaction: Optional[ interactions.Interaction ]
	use_vertex: bool
	http_options: HttpOptions
	client: Optional[ genai.Client ]
	storage_client: Optional[ storage.Client ]
	contents: Optional[ List[ Dict[ str, Any ] ] ]
	input_steps: List[ Dict[ str, Any ] ]
	image_uri: Optional[ str ]
	audio_uri: Optional[ str ]
	file_path: Optional[ str ]
	files: List[ str ]
	content_block: str
	context: List[ Dict[ str, Any ] ]
	urls: List[ str ]
	max_urls: int
	response_schema: Optional[ Dict[ str, Any ] ]
	safety_profile: str
	safety_settings: Optional[ List[ Dict[ str, str ] ] ]
	file_search_store_names: Optional[ List[ str ] ]
	interaction: Optional[ interactions.Interaction ]
	interaction_id: Optional[ str ]
	steps: List[ Any ]
	response: Optional[ interactions.Interaction ]
	output_text: str
	grounding_sources: List[ Dict[ str, Any ] ]
	generation_config: Dict[ str, Any ]
	interaction_response_format: Optional[ List[ Dict[ str, Any ] ] ]
	tool_objects: List[ Dict[ str, Any ] ]
	stream: bool
	stream_handler: Optional[ Callable[ [ str ], None ] ]
	grounding_metadata: Optional[ Any ]
	media_resolution: Optional[ str ]
	reasoning: Optional[ str ]
	request: Dict[ str, Any ]
	source_keys: Set[ Tuple[ str, str, str ] ]
	source_values: List[ Dict[ str, Any ] ]

	def __init__( self, model: str='gemini-3.5-flash-lite' ) -> None:
		"""Initialize the conversational interface.

		Purpose:
			Initialize the model, client configuration, generation settings,
			conversation history, and response collections.

		Args:
			model (str): Gemini model identifier.

		Returns:
			None: Initializes the instance.
		"""
		super( ).__init__( )
		self.model = model
		self.api_version = 'v1beta'
		self.http_options = types.HttpOptions( api_version=self.api_version )
		self.use_vertex = False
		self.client = None
		self.storage_client = None
		self.prompt = None
		self.instructions = None
		self.number = 1
		self.candidate_count = 1
		self.temperature = 0.0
		self.top_p = 0.0
		self.top_k = 0
		self.frequency_penalty = 0.0
		self.presence_penalty = 0.0
		self.max_tokens = 0
		self.stops = [ ]
		self.response_format = None
		self.response_schema = None
		self.response_modalities = [ ]
		self.media_resolution = None
		self.tool_choice = None
		self.tools = [ ]
		self.tool_objects = [ ]
		self.generation_config = { }
		self.interaction_response_format = None
		self.safety_profile = ''
		self.safety_settings = None
		self.contents = None
		self.input_steps = [ ]
		self.content_block = ''
		self.context = [ ]
		self.urls = [ ]
		self.max_urls = 0
		self.files = [ ]
		self.file_search_store_names = [ ]
		self.image_uri = None
		self.audio_uri = None
		self.file_path = None
		self.interaction = None
		self.interaction_id = None
		self.steps = [ ]
		self.response = None
		self.content_response = None
		self.output_text = ''
		self.grounding_metadata = None
		self.grounding_sources = [ ]
		self.stream = False
		self.stream_handler = None
		self.reasoning = None
		self.request = { }
		self.source_keys = set( )
		self.source_values = [ ]
		self.input_context = None
		self.input_schema = None
		self.input_urls = None
		self.checked_model = None
		self.value = None
		self.source = None
		self.default_type = None
		self.source_interaction = None

	@property
	def model_options( self ) -> List[ str ]:
		"""Get the available conversational models.

		Purpose:
			Provide the Gemini model identifiers available to the application.

		Returns:
			List[str]: Conversational model identifiers.
		"""
		return [ 'gemini-3.5-flash-lite', 'gemini-2.5-flash-lite', 'gemini-3.8-flash',
			'gemini-3.1-flash-lite', 'gemini-3.1-pro-preview', 'gemini-3.6-flash', ]

	@property
	def tool_options( self ) -> List[ str ]:
		"""Get the available conversational tools.

		Purpose:
			Provide the tool identifiers supported by the conversational interface.

		Returns:
			List[str]: Available tool identifiers.
		"""
		return [ 'google_search', 'google_maps', 'url_context', 'file_search', 'code_execution', ]

	@property
	def reasoning_options( self ) -> List[ str ]:
		"""Get the supported thinking levels.

		Purpose:
			Provide the thinking levels supported by the selected model.

		Returns:
			List[str]: Available thinking levels.
		"""
		options = [ 'THINKING_LEVEL_UNSPECIFIED', 'LOW', 'MEDIUM', 'HIGH', ]
		if self.model in ('gemini-3.5-flash-lite', 'gemini-3.1-flash-lite', 'gemini-3.6-flash',):
			options.insert( 1, 'MINIMAL' )
		return options

	@property
	def media_options( self ) -> List[ str ]:
		"""Get the available media resolutions.

		Purpose:
			Provide media resolution identifiers retained for compatibility.

		Returns:
			List[str]: Available media resolutions.
		"""
		return [ 'media_resolution_high', 'media_resolution_medium', 'media_resolution_low', ]

	@property
	def choice_options( self ) -> List[ str ]:
		"""Get the available tool selection options.

		Purpose:
			Provide tool selection modes supported by the Interactions API.

		Returns:
			List[str]: Available tool selection modes.
		"""
		return [ 'auto', 'any', 'none', 'validated', ]

	@property
	def include_options( self ) -> List[ str ]:
		"""Get the available response inclusion options.

		Purpose:
			Retain the existing property without exposing unsupported
			response inclusion identifiers.

		Returns:
			List[str]: Response inclusion options.
		"""
		return [ ]

	@property
	def modality_options( self ) -> List[ str ]:
		"""Get the available response modalities.

		Purpose:
			Provide the response modalities available for text generation.

		Returns:
			List[str]: Available response modalities.
		"""
		return [ '', 'text', ]

	@property
	def format_options( self ) -> List[ str ]:
		"""Get the available response formats.

		Purpose:
			Provide the MIME types available for conversational responses.

		Returns:
			List[str]: Available response MIME types.
		"""
		return [ 'text/plain', 'application/json', ]

	def get_supported_tools( self, model: str ) -> List[ str ]:
		"""Get the tools supported by a model.

		Purpose:
			Determine the conversational tools available to the specified model.

		Args:
			model (str): Gemini model identifier.

		Returns:
			List[str]: Supported tool identifiers.

		Raises:
			Error: Raised when tool retrieval fails.
		"""
		try:
			throw_if( 'model', model )
			self.checked_model = model
			options = [ 'google_search', 'url_context', 'file_search', 'code_execution', ]
			if self.supports_google_maps( self.checked_model ):
				options.append( 'google_maps' )
			return options
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Chat'
			exception.method = 'get_supported_tools( self, model: str ) -> List[ str ]'
			Logger( ).write( exception )
			raise exception

	def supports_google_maps( self, model: str ) -> bool:
		"""Determine Google Maps availability.

		Purpose:
			Determine whether the specified model supports Google Maps grounding.

		Args:
			model (str): Gemini model identifier.

		Returns:
			bool: True when Google Maps grounding is supported.

		Raises:
			Error: Raised when model capability evaluation fails.
		"""
		try:
			throw_if( 'model', model )
			self.checked_model = model
			return self.checked_model in ('gemini-3.8-flash', 'gemini-3.6-flash',
				'gemini-3.5-flash', 'gemini-3.5-flash-lite', 'gemini-3.1-pro-preview',
				'gemini-3.1-flash-lite', 'gemini-2.5-flash-lite',)

		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Chat'
			exception.method = 'supports_google_maps( self, model: str ) -> bool'
			Logger( ).write( exception )
			raise exception

	def normalize_value( self, value: Any  ) -> Any:
		"""Normalize a response value.

		Purpose:
			Convert Gemini response objects and nested collections into
			JSON-compatible Python values.

		Args:
			value (Any): Response value.

		Returns:
			Any: Normalized response value.

		Raises:
			Error: Raised when value normalization fails.
		"""
		try:
			throw_if( 'value', value )
			self.value = value
			if isinstance( self.value, BaseModel ):
				return self.value.model_dump( mode='json', exclude_none=True )
			if isinstance( self.value, dict ):
				result = { key: self.normalize_value( item ) for key, item in self.value.items( ) }
				self.value = value
				return result
			if isinstance( self.value, (list, tuple, set) ):
				result = [ self.normalize_value( item ) for item in self.value ]
				self.value = value
				return result
			if self.value is None or isinstance( self.value, (str, int, float, bool) ):
				return self.value
			return str( self.value )
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Chat'
			exception.method = 'normalize_value( self, value: Any=None ) -> Any'
			Logger( ).write( exception )
			raise exception

	def normalize_context( self, context: List[ Dict[ str, Any ] ]=None ) -> List[ Dict[ str, Any ] ]:
		"""Normalize conversation history.

		Purpose:
			Convert conversation messages and existing interaction steps
			into Gemini Interactions input steps.

		Args:
			context (Optional[List[Dict[str, Any]]]): Conversation history.

		Returns:
			List[Dict[str, Any]]: Normalized conversational history.

		Raises:
			Error: Raised when conversation normalization fails.
		"""
		try:
			self.input_context = context
			self.context = [ ]
			for message in self.input_context or [ ]:
				if 'type' in message:
					self.context.append( self.normalize_value( message ) )
					continue
				role = message[ 'role' ]
				content = message[ 'content' ]
				if isinstance( content, list ):
					content = '\n'.join( content )
				step_type = \
				{ 'user': 'user_input', 'assistant': 'model_output', 'model': 'model_output', }[
					role ]
				self.context.append(
					{ 'type': step_type, 'content': [ { 'type': 'text', 'text': content, }, ], } )
			return self.context
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Chat'
			exception.method = 'normalize_context( self, **args ) -> List[ Dict[ str, Any ] ]'
			Logger( ).write( exception )
			raise exception

	def build_urls( self, urls: Optional[ List[ str ] ]=None, max_urls: int=0 ) -> List[ str ]:
		"""Build the reference URL collection.

		Purpose:
			Collect distinct reference URLs while preserving their
			original order and applying the requested limit.

		Args:
			urls (Optional[List[str]]): Reference URLs.
			max_urls (int): Maximum number of URLs. Zero retains all URLs.

		Returns:
			List[str]: Reference URLs.

		Raises:
			Error: Raised when URL processing fails.
		"""
		try:
			self.input_urls = urls
			self.max_urls = max_urls
			self.urls = [ ]
			for url in self.input_urls or [ ]:
				if url not in self.urls:
					self.urls.append( url )
			if self.max_urls > 0:
				self.urls = self.urls[ :self.max_urls ]
			return self.urls
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Chat'
			exception.method = 'build_urls( self, **args ) -> List[ str ]'
			Logger( ).write( exception )
			raise exception

	def build_input( self, prompt: str, content: str='',
		context: Optional[ List[ Dict[ str, Any ] ] ]=None, urls: Optional[ List[ str ] ]=None,
		max_urls: int=0 ) -> List[ Dict[ str, Any ] ]:
		"""Build conversational input.

		Purpose:
			Combine previous conversation steps, supplemental text,
			reference URLs, and the current user prompt.

		Args:
			prompt (str): User prompt.
			content (str): Supplemental text.
			context (Optional[List[Dict[str, Any]]]): Conversation history.
			urls (Optional[List[str]]): Reference URLs.
			max_urls (int): Maximum number of reference URLs.

		Returns:
			List[Dict[str, Any]]: Complete interaction input.

		Raises:
			Error: Raised when input construction fails.
		"""
		try:
			throw_if( 'prompt', prompt )
			self.prompt = prompt
			self.content_block = content
			self.input_context = context
			self.input_urls = urls
			self.max_urls = max_urls
			self.normalize_context( self.input_context )
			self.build_urls( self.input_urls, self.max_urls )
			self.input_steps = self.context.copy( )
			parts: List[ str ] = [ ]
			if self.content_block:
				parts.append( self.content_block )
			if self.urls:
				references = '\n'.join( f'- {url}' for url in self.urls )
				parts.append( f'Reference URLs:\n{references}' )
			parts.append( self.prompt )
			self.input_steps.append( { 'type': 'user_input',
				'content': [ { 'type': 'text', 'text': '\n\n'.join( parts ), }, ], } )
			self.contents = self.input_steps.copy( )
			return self.input_steps
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Chat'
			exception.method = "build_input( self, **args ) -> List[ Dict[ str, Any ] ]"
			Logger( ).write( exception )
			raise exception

	def build_generation_config( self, temperature: float=0.0, top_p: float=0.0, top_k: int=0,
		max_tokens: int=0, stops: Optional[ List[ str ] ]=None, reasoning: str='',
		tool_choice: Optional[ str ]=None ) -> Dict[ str, Any ]:
		"""Build the generation configuration.

		Purpose:
			Construct the generation settings supported by the Gemini
			Interactions API.

		Args:
			temperature (float): Retained temperature setting.
			top_p (float): Retained nucleus sampling setting.
			top_k (int): Retained token sampling setting.
			max_tokens (int): Maximum number of output tokens.
			stops (Optional[List[str]]): Literal stop sequences.
			reasoning (str): Thinking level.
			tool_choice (Optional[str]): Tool selection mode.

		Returns:
			Dict[str, Any]: Interaction generation configuration.

		Raises:
			Error: Raised when generation configuration construction fails.
		"""
		try:
			self.temperature = temperature
			self.top_p = top_p
			self.top_k = top_k
			self.max_tokens = max_tokens
			self.stops = stops
			self.reasoning = reasoning
			self.tool_choice = tool_choice
			self.generation_config = { }
			if self.max_tokens:
				self.generation_config[ 'max_output_tokens' ] = self.max_tokens
			if self.stops:
				self.generation_config[ 'stop_sequences' ] = self.stops.copy( )
			if self.reasoning:
				level = self.reasoning.upper( )
				if level in self.reasoning_options and level != 'THINKING_LEVEL_UNSPECIFIED':
					self.generation_config[ 'thinking_level' ] = level.lower( )
			if self.tool_choice:
				self.generation_config[ 'tool_choice' ] = self.tool_choice
			return self.generation_config
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Chat'
			exception.method = "build_generation_config( self, **args ) -> Dict[ str, Any ]"
			Logger( ).write( exception )
			raise exception

	def parse_response_schema( self,
		response_schema: Optional[ Union[ str, Dict[ str, Any ] ] ]=None ) -> Dict[ str, Any ]:
		"""Parse the response schema.

		Purpose:
			Convert a serialized JSON schema into a dictionary or retain
			a schema supplied as a dictionary.

		Args:
			response_schema (Optional[Union[str, Dict[str, Any]]]): JSON schema.

		Returns:
			Optional[Dict[str, Any]]: Parsed response schema.

		Raises:
			Error: Raised when schema parsing fails.
		"""
		try:
			self.input_schema = response_schema
			self.response_schema = None
			if isinstance( self.input_schema, dict ):
				self.response_schema = self.input_schema
			
			elif self.input_schema:
				schema_text = self.input_schema.strip( )
				if schema_text:
					self.response_schema = json.loads( schema_text )
			return self.response_schema
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Chat'
			exception.method = 'parse_response_schema( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception

	def build_response_format( self, response_format: str='',
		response_schema: Optional[ Union[ str, Dict[ str, Any ] ] ]=None,
		modalities: Optional[ List[ str ] ]=None ) -> Optional[ List[ Dict[ str, Any ] ] ]:
		"""Build the interaction response format.

		Purpose:
			Configure plain text, JSON, or structured JSON output.

		Args:
			response_format (str): Requested response MIME type.
			response_schema (Optional[Union[str, Dict[str, Any]]]): JSON schema.
			modalities (Optional[List[str]]): Requested response modalities.

		Returns:
			Optional[List[Dict[str, Any]]]: Interaction response format.

		Raises:
			Error: Raised when response format construction fails.
		"""
		try:
			self.response_format = response_format
			self.input_schema = response_schema
			self.response_modalities = modalities
			self.parse_response_schema( self.input_schema )
			self.interaction_response_format = None
			if self.response_schema is not None:
				self.interaction_response_format = [
					{ 'type': 'text', 'mime_type': 'application/json',
						'schema': self.response_schema, }, ]
			
			elif self.response_format == 'application/json':
				self.interaction_response_format = [
					{ 'type': 'text', 'mime_type': self.response_format, }, ]
			return self.interaction_response_format
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Chat'
			exception.method = "build_response_format( self, **args ) -> List[ Dict[ str, Any ] ]"
			Logger( ).write( exception )
			raise exception

	def build_tools( self, tools: Optional[ List[ str ] ]=None, urls: Optional[ List[ str ] ]=None,
		file_search_store_names: Optional[ List[ str ] ]=None ) -> List[ Dict[ str, Any ] ]:
		"""Build the interaction tools.

		Purpose:
			Construct tool definitions for Google Search, Google Maps,
			URL context, code execution, and File Search.

		Args:
			tools (Optional[List[str]]): Selected tools.
			urls (Optional[List[str]]): Reference URLs.
			file_search_store_names (Optional[List[str]]): File Search Store names.

		Returns:
			List[Dict[str, Any]]: Interaction tool definitions.

		Raises:
			Error: Raised when tool construction fails.
		"""
		try:
			self.tools = tools
			self.input_urls = urls
			self.file_search_store_names = file_search_store_names
			self.tool_objects = [ ]
			if self.input_urls is not self.urls:
				self.build_urls( self.input_urls, self.max_urls )
			selected = self.tools or [ ]
			if 'google_search' in selected:
				self.tool_objects.append( { 'type': 'google_search', } )
			if 'google_maps' in selected and self.supports_google_maps( self.model ):
				self.tool_objects.append( { 'type': 'google_maps', } )
			if 'url_context' in selected or self.urls:
				self.tool_objects.append( { 'type': 'url_context', } )
			if 'code_execution' in selected:
				self.tool_objects.append( { 'type': 'code_execution', } )
			if 'file_search' in selected and not self.file_search_store_names:
				raise ValueError( 'Select a File Search Store before querying.' )
			if self.file_search_store_names:
				self.tool_objects.append( { 'type': 'file_search',
					'file_search_store_names': self.file_search_store_names, } )
			return self.tool_objects
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Chat'
			exception.method = 'build_tools( self, **args ) -> List[ Dict[ str, Any ] ]'
			Logger( ).write( exception )
			raise exception

	def append_source( self, source: Dict[ str, Any ], default_type: str ) -> None:
		"""Append a grounding source.

		Purpose:
			Extract source metadata and retain distinct grounding references.

		Args:
			source (Dict[str, Any]): Grounding source metadata.
			default_type (str): Default grounding source type.

		Returns:
			None: Updates the grounding source collection.

		Raises:
			Error: Raised when source processing fails.
		"""
		try:
			throw_if( 'source', source )
			throw_if( 'default_type', default_type )
			self.source = source
			self.default_type = default_type
			source_type = self.source.get( 'type' ) or self.default_type
			source_title = (self.source.get( 'title' ) or self.source.get(
				'display_name' ) or self.source.get( 'file_name' ) or self.source.get(
				'name' ) or '')
			source_url = (self.source.get( 'uri' ) or self.source.get( 'url' ) or self.source.get(
				'source_url' ) or self.source.get( 'document_uri' ) or '')
			source_text = (
					self.source.get( 'text' ) or self.source.get( 'snippet' ) or self.source.get(
				'quote' ) or self.source.get( 'source' ) or self.source.get(
				'search_suggestions' ) or '')
			source_file_id = (self.source.get( 'file_id' ) or self.source.get(
				'file_name' ) or self.source.get( 'document_name' ) or '')
			if not isinstance( source_type, str ):
				source_type = self.default_type
			if not isinstance( source_title, str ):
				source_title = str( source_title )
			if not isinstance( source_url, str ):
				source_url = str( source_url )
			if not isinstance( source_text, str ):
				source_text = str( source_text )
			if not isinstance( source_file_id, str ):
				source_file_id = str( source_file_id )
			source_title = source_title.strip( )
			source_url = source_url.strip( )
			source_text = source_text.strip( )
			source_file_id = source_file_id.strip( )
			if not any( (source_title, source_url, source_text, source_file_id) ):
				return
			source_key = (source_type, source_url or source_file_id or source_title, source_text,)
			if source_key in self.source_keys:
				return
			self.source_keys.add( source_key )
			self.source_values.append( { 'type': source_type, 'title': source_title or None,
				'snippet': source_text or None, 'url': source_url or None,
				'files_id': source_file_id or None, 'metadata': self.source, } )

		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Chat'
			exception.method = 'append_source( self, **args ) -> None'
			Logger( ).write( exception )
			raise exception

	def extract_grounding_sources( self, interaction: interactions.Interaction ) -> List[ Dict[ str, Any ] ]:
		"""Extract grounding sources.

		Purpose:
			Collect citations and tool results associated with a completed
			Gemini interaction.

		Args:
			interaction (interactions.Interaction): Completed interaction.

		Returns:
			List[Dict[str, Any]]: Distinct grounding references.

		Raises:
			Error: Raised when source extraction fails.
		"""
		try:
			throw_if( 'interaction', interaction )
			self.source_interaction = interaction
			self.source_values = [ ]
			self.source_keys = set( )
			source_steps = self.normalize_value( self.source_interaction.steps or [ ] )
			for step in source_steps:
				step_type = step[ 'type' ]
				if step_type == 'model_output':
					for block in step.get( 'content' ) or [ ]:
						for annotation in block.get( 'annotations' ) or [ ]:
							if isinstance( annotation, dict ) and annotation:
								annotation_type = annotation.get( 'type' ) or 'citation'
								if not isinstance( annotation_type, str ):
									annotation_type = 'citation'
								self.append_source( annotation, annotation_type )
				
				elif step_type in ('google_search_result', 'file_search_result',
					'url_context_result', 'google_maps_result', 'code_execution_result',):
					result = step.get( 'result' )
					if isinstance( result, list ):
						for item in result:
							if isinstance( item, dict ) and item:
								self.append_source( item, step_type )
					
					elif isinstance( result, dict ) and result:
						self.append_source( result, step_type )
			self.grounding_sources = self.source_values.copy( )
			return self.grounding_sources
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Chat'
			exception.method = 'extract_grounding_sources( self, *args ) -> List[ Dict[ str, Any ] ]'
			Logger( ).write( exception )
			raise exception

	def capture_interaction( self, interaction: interactions.Interaction ) -> None:
		"""Capture a completed interaction.

		Purpose:
			Store the interaction response, identifier, output steps,
			generated text, and grounding references.

		Args:
			interaction (interactions.Interaction): Completed interaction.

		Returns:
			None: Updates the interaction state.

		Raises:
			Error: Raised when interaction capture fails.
		"""
		try:
			throw_if( 'interaction', interaction )
			self.interaction = interaction
			self.response = self.interaction
			self.content_response = self.interaction
			self.interaction_id = self.interaction.id
			self.steps = [ ]
			if self.interaction.steps:
				self.steps.extend( self.interaction.steps )
			self.output_text = (self.interaction.output_text or '').strip( )
			self.extract_grounding_sources( self.interaction )
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Chat'
			exception.method = 'capture_interaction( self, interaction: Interaction ) -> None'
			Logger( ).write( exception )
			raise exception

	def get_grounding_sources( self ) -> List[ Dict[ str, Any ] ]:
		"""Get the grounding sources.

		Purpose:
			Retrieve the grounding references associated with the most
			recent interaction.

		Returns:
			List[Dict[str, Any]]: Captured grounding references.

		Raises:
			Error: Raised when grounding source retrieval fails.
		"""
		try:
			return self.grounding_sources.copy( )
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Chat'
			exception.method = 'get_grounding_sources( self ) -> List[ Dict[ str, Any ] ]'
			Logger( ).write( exception )
			raise exception

	def get_structured_history( self ) -> List[ Dict[ str, Any ] ]:
		"""Get the structured conversation history.

		Purpose:
			Combine conversational input and response steps for subsequent
			stateless interactions.

		Returns:
			List[Dict[str, Any]]: Structured conversation history.

		Raises:
			Error: Raised when history construction fails.
		"""
		try:
			history: List[ Dict[ str, Any ] ] = [ ]
			for step in self.input_steps:
				input_step = self.normalize_value( step )
				if isinstance( input_step, dict ) and input_step:
					history.append( input_step )
			for step in self.steps:
				output_step = self.normalize_value( step )
				if isinstance( output_step, dict ) and output_step:
					history.append( output_step )
			return history
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Chat'
			exception.method = 'get_structured_history( self ) -> List[ Dict[ str, Any ] ]'
			Logger( ).write( exception )
			raise exception

	def generate_text_stream( self ) -> str:
		"""Generate a streaming text response.

		Purpose:
			Process streaming interaction events, assemble response steps,
			forward generated text, and capture the completed interaction.

		Returns:
			str: Generated response text.

		Raises:
			Error: Raised when streaming or response processing fails.
		"""
		try:
			self.stream = True
			self.request = self.request.copy( )
			self.request[ 'stream' ] = self.stream
			self.output_text = ''
			self.grounding_sources = [ ]
			steps: Dict[ int, Dict[ str, Any ] ] = { }
			arguments: Dict[ int, List[ str ] ] = { }
			text_chunks: List[ str ] = [ ]
			completed_interaction = None
			stream_response = self.client.interactions.create( **self.request )
			for event in stream_response:
				event_type = event.event_type
				if event_type == 'step.start':
					steps[ event.index ] = self.normalize_value( event.step )
				
				elif event_type == 'step.delta':
					step = steps[ event.index ]
					delta = self.normalize_value( event.delta )
					kind = delta.pop( 'type' )
					if kind == 'text':
						content = step.setdefault( 'content', [ ] )
						if not content or content[ -1 ][ 'type' ] != 'text':
							content.append( { 'type': 'text', 'text': '', } )
						content[ -1 ][ 'text' ] += delta[ 'text' ]
						text_chunks.append( delta[ 'text' ] )
						if self.stream_handler is not None:
							self.stream_handler( delta[ 'text' ] )
					
					elif kind == 'text_annotation_delta':
						annotations = step[ 'content' ][ -1 ].setdefault( 'annotations', [ ] )
						annotations.extend( delta[ 'annotations' ] )
					
					elif kind == 'thought_summary':
						step.setdefault( 'summary', [ ] ).append( delta[ 'content' ] )
					
					elif kind == 'thought_signature':
						step[ 'signature' ] = delta[ 'signature' ]
					
					elif kind == 'arguments_delta':
						arguments.setdefault( event.index, [ ] ).append( delta[ 'arguments' ] )
					
					elif kind.endswith( ('_call', '_result') ):
						for key, value in delta.items( ):
							if key == 'result' and key in step and isinstance( value, (list,
								str) ):
								step[ key ] += value
							else:
								step[ key ] = value
					
					else:
						raise ValueError( f'Unsupported text stream delta: {kind}' )
				
				elif event_type == 'step.stop':
					if event.index in arguments:
						argument_text = ''.join( arguments.pop( event.index ) )
						if argument_text:
							steps[ event.index ][ 'arguments' ] = json.loads( argument_text )
				
				elif event_type == 'interaction.completed':
					completed_interaction = event.interaction
				
				elif event_type == 'error':
					message = event.error.message if event.error else 'Gemini stream failed.'
					raise RuntimeError( message )
			if completed_interaction is None:
				raise RuntimeError( 'Gemini stream ended before completion.' )
			if completed_interaction.status != 'completed':
				raise RuntimeError(
					f'Gemini interaction ended with status {completed_interaction.status}.' )
			self.steps = completed_interaction.steps or [ steps[ index ] for index in
				sorted( steps ) ]
			completed = self.normalize_value( completed_interaction )
			completed[ 'steps' ] = self.normalize_value( self.steps )
			self.interaction = interactions.Interaction.model_validate( completed )
			self.capture_interaction( self.interaction )
			if not self.output_text:
				self.output_text = ''.join( text_chunks ).strip( )
			if not self.output_text:
				self.output_text = ''.join(
					part[ 'text' ] for step in self.normalize_value( self.steps ) if
					step[ 'type' ] == 'model_output' for part in step[ 'content' ] if
					part[ 'type' ] == 'text' ).strip( )
			if not self.output_text:
				raise ValueError( 'Gemini returned an empty streaming response.' )
			return self.output_text

		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Chat'
			exception.method = 'generate_text_stream( self ) -> str'
			Logger( ).write( exception )
			raise exception

	def generate_text( self, prompt: str, model: str, number: int=1, temperature: float=0.0,
		top_p: float=0.0, top_k: int=0, frequency: float=0.0, presence: float=0.0,
		max_tokens: int=0, stops: Optional[ List[ str ] ]=None, instruct: str='',
		response_format: str='', tools: Optional[ List[ str ] ]=None,
		tool_choice: Optional[ str ]=None, reasoning: str='',
		modalities: Optional[ List[ str ] ]=None, media_resolution: str='',
		context: Optional[ List[ Dict[ str, Any ] ] ]=None, content: str='',
		urls: Optional[ List[ str ] ]=None, max_urls: int=0,
		response_schema: Optional[ Union[ str, Dict[ str, Any ] ] ]='',
		safety_profile: str='', file_search_store_names: Optional[ List[ str ] ]=None,
		stream: bool=False, stream_handler: Optional[ Callable[ [ str ], None ] ]=None ) -> str:
		"""Generate a conversational text response.

		Purpose:
			Submit conversational input, system instructions, generation
			settings, and tool definitions to the Gemini Interactions API.

		Args:
			prompt (str): User prompt.
			model (str): Gemini model identifier.
			number (int): Retained candidate count setting.
			temperature (float): Retained temperature setting.
			top_p (float): Retained nucleus sampling setting.
			top_k (int): Retained token sampling setting.
			frequency (float): Retained frequency penalty setting.
			presence (float): Retained presence penalty setting.
			max_tokens (int): Maximum number of output tokens.
			stops (Optional[List[str]]): Literal stop sequences.
			instruct (str): System instructions.
			response_format (str): Requested response MIME type.
			tools (Optional[List[str]]): Selected conversational tools.
			tool_choice (Optional[str]): Tool selection mode.
			reasoning (str): Requested thinking level.
			modalities (Optional[List[str]]): Requested response modalities.
			media_resolution (str): Retained media resolution setting.
			context (Optional[List[Dict[str, Any]]]): Conversation history.
			content (str): Supplemental text.
			urls (Optional[List[str]]): Reference URLs.
			max_urls (int): Maximum number of reference URLs.
			response_schema (Optional[Union[str, Dict[str, Any]]]): JSON schema.
			safety_profile (str): Safety filtering threshold.
			file_search_store_names (Optional[List[str]]): File Search Store names.
			stream (bool): Enable streaming output.
			stream_handler (Optional[Callable[[str], None]]): Streaming callback.

		Returns:
			str: Generated response text.

		Raises:
			Error: Raised when generation or response processing fails.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'model', model )
			self.prompt = prompt
			self.model = model
			self.number = number
			self.candidate_count = number
			self.temperature = temperature
			self.top_p = top_p
			self.top_k = top_k
			self.frequency_penalty = frequency
			self.presence_penalty = presence
			self.max_tokens = max_tokens
			self.stops = stops
			self.instructions = instruct
			self.response_format = response_format
			self.tools = tools
			self.tool_choice = tool_choice
			self.reasoning = reasoning
			self.response_modalities = modalities
			self.media_resolution = media_resolution
			self.input_context = context
			self.content_block = content
			self.input_urls = urls
			self.max_urls = max_urls
			self.input_schema = response_schema
			self.safety_profile = safety_profile
			self.file_search_store_names = file_search_store_names
			self.stream = stream
			self.stream_handler = stream_handler
			self.build_input( prompt=self.prompt, content=self.content_block,
				context=self.input_context, urls=self.input_urls, max_urls=self.max_urls, )
			self.build_generation_config( temperature=self.temperature, top_p=self.top_p,
				top_k=self.top_k, max_tokens=self.max_tokens, stops=self.stops,
				reasoning=self.reasoning, tool_choice=self.tool_choice, )
			self.build_response_format( response_format=self.response_format,
				response_schema=self.input_schema, modalities=self.response_modalities, )
			self.build_tools( tools=self.tools, urls=self.urls,
				file_search_store_names=self.file_search_store_names, )
			self.client = genai.Client( vertexai=self.use_vertex, api_key=self.api_key,
				http_options=self.http_options, )
			self.request = { 'model': self.model, 'input': self.input_steps, 'stream': self.stream,
				'store': False, }
			if self.instructions:
				self.request[ 'system_instruction' ] = self.instructions
			if self.tool_objects:
				self.request[ 'tools' ] = self.tool_objects
			if self.generation_config:
				self.request[ 'generation_config' ] = self.generation_config
			if self.interaction_response_format is not None:
				self.request[ 'response_format' ] = self.interaction_response_format
			self.safety_settings = None
			if self.safety_profile:
				self.safety_settings = [
					{ 'type': category, 'threshold': self.safety_profile.lower( ),
					} for category in
					('hate_speech', 'dangerous_content', 'harassment', 'sexually_explicit',) ]
				self.request[ 'safety_settings' ] = self.safety_settings
			if self.stream:
				return self.generate_text_stream( )
			self.interaction = self.client.interactions.create( **self.request )
			self.capture_interaction( self.interaction )
			if not self.output_text:
				raise ValueError( 'Gemini returned an empty Interactions response.' )
			return self.output_text

		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Chat'
			exception.method = "generate_text( self, **args ) -> str"
			Logger( ).write( exception )
			raise exception

class Images( Gemini ):
	"""Provides Gemini image generation, analysis, and editing.

	Purpose:
		Manage multimodal input, image generation settings, response formats,
		Google Search grounding, image editing, and response extraction through
		the Gemini Interactions API.

	Attributes:
		model (str): Gemini image model selected for the interaction.
		checked_model (Optional[str]): Model evaluated for supported capabilities.
		client (Optional[genai.Client]): Gemini API client.
		http_options (HttpOptions): HTTP configuration for the Gemini client.
		aspect_ratio (Optional[str]): Requested output image aspect ratio.
		size (Optional[str]): Requested image generation size.
		resolution (Optional[str]): Requested output image resolution.
		max_output_tokens (Optional[int]): Maximum generated output token count.
		output_mime_type (Optional[str]): Requested output image MIME type.
		response_mode (Optional[str]): Requested response modality selection.
		response_format_value (Optional[Union[Dict[str, Any], List[Dict[str, Any]]]]):
			Interaction response format containing text or image specifications.
		generation_config (Dict[str, Any]): Generation settings submitted to Gemini.
		input_content (List[Dict[str, Any]]): Text and image input content blocks.
		tool_objects (List[Dict[str, Any]]): Google Search tool definitions.
		interaction (Optional[interactions.Interaction]): Most recent interaction.
		response (Optional[interactions.Interaction]): Original provider response.
		output_text (str): Text extracted from the interaction.
		output_image_content (Optional[Any]): Generated image content returned by Gemini.
		grounding_metadata (Optional[Any]): Grounding information from search results.
		grounding_sources (List[Dict[str, Any]]): Search result records.
		file_path (Optional[str]): Local image supplied for analysis or editing.
		grounded (bool): Enables Google Search web grounding.
		image_only (bool): Selects image output when no modality is specified.
		image_search (bool): Enables Google Image Search grounding.
		media_resolution (Optional[str]): Input media resolution setting.
		request (Dict[str, Any]): Prepared Gemini interaction request.
	"""

	checked_model: Optional[ str ]
	client: Optional[ genai.Client ]
	http_options: HttpOptions
	aspect_ratio: Optional[ str ]
	size: Optional[ str ]
	resolution: Optional[ str ]
	max_output_tokens: Optional[ int ]
	output_mime_type: Optional[ str ]
	response_mode: Optional[ str ]
	response_format_value: Optional[ Union[ Dict[ str, Any ], List[ Dict[ str, Any ] ] ] ]
	generation_config: Dict[ str, Any ]
	input_content: List[ Dict[ str, Any ] ]
	tool_objects: List[ Dict[ str, Any ] ]
	interaction: Optional[ interactions.Interaction ]
	response: Optional[ interactions.Interaction ]
	output_text: str
	output_image_content: Optional[ Any ]
	grounding_metadata: Optional[ Any ]
	grounding_sources: List[ Dict[ str, Any ] ]
	file_path: Optional[ str ]
	grounded: bool
	image_only: bool
	image_search: bool
	media_resolution: Optional[ str ]
	request: Dict[ str, Any ]

	def __init__( self, model: str='gemini-3.1-flash-image' ) -> None:
		"""Initialize the image interface.

		Purpose:
			Initialize the Gemini client configuration, model selection,
			image generation settings, and response collections.

		Args:
			model (str): Gemini image model identifier.

		Returns:
			None: Initializes the instance.
		"""
		super( ).__init__( )
		self.model = model
		self.api_version = 'v1beta'
		self.http_options = types.HttpOptions( api_version=self.api_version )
		self.client = None
		self.checked_model = None
		self.prompt = None
		self.number = 1
		self.instructions = None
		self.temperature = None
		self.top_p = None
		self.top_k = None
		self.frequency_penalty = None
		self.presence_penalty = None
		self.candidate_count = None
		self.max_tokens = None
		self.max_output_tokens = None
		self.aspect_ratio = None
		self.size = None
		self.resolution = None
		self.media_resolution = None
		self.output_mime_type = None
		self.response_mode = None
		self.response_modalities = [ ]
		self.tools = [ ]
		self.tool_choice = None
		self.input_content = [ ]
		self.response_format_value = None
		self.generation_config = { }
		self.tool_objects = [ ]
		self.interaction = None
		self.response = None
		self.content_response = None
		self.image_response = None
		self.output_text = ''
		self.output_image_content = None
		self.grounding_metadata = None
		self.grounding_sources = [ ]
		self.file_path = None
		self.grounded = False
		self.image_only = False
		self.image_search = False
		self.request = { }

	@property
	def model_options( self ) -> List[ str ]:
		"""Get the available image models.

		Purpose:
			Provide the Gemini image model identifiers available for
			image generation, analysis, and editing.

		Returns:
			List[str]: Available image model identifiers.
		"""
		return [ 'gemini-3.1-flash-lite-image', 'gemini-3.1-flash-image', 'gemini-3-pro-image', ]

	@property
	def include_options( self ) -> List[ str ]:
		"""Get the response inclusion options.

		Purpose:
			Preserve the existing response inclusion interface without
			exposing unsupported provider-specific identifiers.

		Returns:
			List[str]: Additional response inclusion options.
		"""
		return [ ]

	@property
	def aspect_options( self ) -> List[ str ]:
		"""Get the supported image aspect ratios.

		Purpose:
			Provide the output aspect ratios available for the selected
			Gemini image model.

		Returns:
			List[str]: Supported image aspect ratios.
		"""
		ratios = [ '1:1', '2:3', '3:2', '3:4', '4:3', '4:5', '5:4', '9:16', '16:9', '21:9', ]
		if self.model == 'gemini-3.1-flash-image':
			ratios.extend( [ '1:4', '1:8', '4:1', '8:1', ] )
		return ratios

	@property
	def media_options( self ) -> List[ str ]:
		"""Get the available media resolutions.

		Purpose:
			Provide the existing input media resolution identifiers.

		Returns:
			List[str]: Available media resolution identifiers.
		"""
		return [ 'media_resolution_high', 'media_resolution_medium', 'media_resolution_low', ]

	@property
	def modality_options( self ) -> List[ str ]:
		"""Get the available response modalities.

		Purpose:
			Provide the response selections available for image generation,
			image analysis, and image editing.

		Returns:
			List[str]: Available response modalities.
		"""
		return [ 'text', 'image', 'text_and_image', ]

	@property
	def reasoning_options( self ) -> List[ str ]:
		"""Get the available image reasoning levels.

		Purpose:
			Provide the configurable thinking levels supported by the
			selected image model.

		Returns:
			List[str]: Available thinking levels.
		"""
		if self.model in ('gemini-3.1-flash-image', 'gemini-3.1-flash-lite-image',):
			return [ 'unspecified', 'minimal', 'high', ]

		return [ 'unspecified' ]

	@property
	def size_options( self ) -> List[ str ]:
		"""Get the available output image sizes.

		Purpose:
			Provide the image generation resolutions supported by the
			selected Gemini image model.

		Returns:
			List[str]: Supported output image sizes.
		"""
		if self.model == 'gemini-3.1-flash-lite-image':
			return [ '1K' ]
		if self.model == 'gemini-3-pro-image':
			return [ '1K', '2K', '4K', ]
		return [ '512', '1K', '2K', '4K', ]

	@property
	def tool_options( self ) -> List[ str ]:
		"""Get the available image grounding tools.

		Purpose:
			Provide Google Search and Google Image Search options supported
			by the selected image model.

		Returns:
			List[str]: Available grounding tool identifiers.
		"""
		if self.model == 'gemini-3.1-flash-image':
			return [ 'google_search', 'image_search', ]
		if self.model == 'gemini-3-pro-image':
			return [ 'google_search' ]
		return [ ]

	@property
	def choice_options( self ) -> List[ str ]:
		"""Get the available tool selection options.

		Purpose:
			Provide the tool selection modes exposed by the Gemini
			Interactions API.

		Returns:
			List[str]: Available tool selection modes.
		"""
		return [ 'auto', 'any', 'none', 'validated', ]

	@property
	def format_options( self ) -> List[ str ]:
		"""Get the available image response formats.

		Purpose:
			Provide the MIME types available for generated image output.

		Returns:
			List[str]: Available output image MIME types.
		"""
		return self.mime_options

	@property
	def mime_options( self ) -> List[ str ]:
		"""Get the supported output image MIME types.

		Purpose:
			Provide the image encoding formats supported by the Gemini
			Interactions API.

		Returns:
			List[str]: Supported image MIME types.
		"""
		return [ 'image/jpeg', 'image/png', ]

	@property
	def resolution_options( self ) -> List[ str ]:
		"""Get the available image resolutions.

		Purpose:
			Expose the selected model's image size options through the
			existing resolution interface.

		Returns:
			List[str]: Supported generation resolutions.
		"""
		return self.size_options

	def supports_image_size( self, model: str ) -> bool:
		"""Determine image size support.

		Purpose:
			Determine whether the specified Gemini model supports an
			explicit output image size.

		Args:
			model (str): Gemini image model identifier.

		Returns:
			bool: True when the model supports image size selection.

		Raises:
			Error: Raised when model capability evaluation fails.
		"""
		try:
			throw_if( 'model', model )
			self.checked_model = model
			return self.checked_model in self.model_options
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Images'
			exception.method = 'supports_image_size( self, model: str ) -> bool'
			Logger( ).write( exception )
			raise exception

	def supports_search_grounding( self, model: str ) -> bool:
		"""Determine Google Search grounding support.

		Purpose:
			Determine whether the specified Gemini image model supports
			grounding with Google Search.

		Args:
			model (str): Gemini image model identifier.

		Returns:
			bool: True when Google Search grounding is supported.

		Raises:
			Error: Raised when model capability evaluation fails.
		"""
		try:
			throw_if( 'model', model )
			self.checked_model = model
			return self.checked_model in ('gemini-3.1-flash-image', 'gemini-3-pro-image',)
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Images'
			exception.method = 'supports_search_grounding( self, model: str ) -> bool'
			Logger( ).write( exception )
			raise exception

	def supports_image_search( self, model: str ) -> bool:
		"""Determine Google Image Search support.

		Purpose:
			Determine whether the specified Gemini image model supports
			grounding with Google Image Search.

		Args:
			model (str): Gemini image model identifier.

		Returns:
			bool: True when Google Image Search is supported.

		Raises:
			Error: Raised when model capability evaluation fails.
		"""
		try:
			throw_if( 'model', model )
			self.checked_model = model
			return self.checked_model == 'gemini-3.1-flash-image'
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Images'
			exception.method = 'supports_image_search( self, model: str ) -> bool'
			Logger( ).write( exception )
			raise exception

	def normalize_response_modalities( self, response_modalities: Optional[ str ]=None,
		image_only: bool=False ) -> List[ str ]:
		"""Normalize the requested response modalities.

		Purpose:
			Translate the application's response selection into the text
			and image modality identifiers used by Gemini.

		Args:
			response_modalities (Optional[str]): Requested response selection.
			image_only (bool): Select image output when no modality is specified.

		Returns:
			List[str]: Normalized response modalities.

		Raises:
			Error: Raised when modality normalization fails.
		"""
		try:
			self.response_mode = response_modalities
			self.image_only = image_only
			if self.response_mode:
				mode = self.response_mode.lower( )
				if mode == 'text_and_image':
					self.response_modalities = [ 'text', 'image' ]
				
				elif mode == 'image':
					self.response_modalities = [ 'image' ]
				
				elif mode == 'text':
					self.response_modalities = [ 'text' ]
				
				else:
					raise ValueError( 'Unsupported response modality.' )
			
			elif self.image_only:
				self.response_modalities = [ 'image' ]
			
			else:
				self.response_modalities = [ 'text' ]
			return self.response_modalities
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Images'
			exception.method = 'normalize_response_modalities( self, *args ) -> List[ str ]'
			Logger( ).write( exception )
			raise exception

	def get_image_mime_type( self, path: str ) -> str:
		"""Get the input image MIME type.

		Purpose:
			Determine the MIME type associated with the supplied local
			image file extension.

		Args:
			path (str): Local image file path.

		Returns:
			str: Image MIME type.

		Raises:
			Error: Raised when the image MIME type cannot be determined.
		"""
		try:
			throw_if( 'path', path )
			self.file_path = path
			extensions = { '.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.png': 'image/png',
				'.webp': 'image/webp', '.gif': 'image/gif', }
			suffix = Path( self.file_path ).suffix.lower( )
			return extensions[ suffix ]
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Images'
			exception.method = 'get_image_mime_type( self, path: str ) -> str'
			Logger( ).write( exception )
			raise exception

	def build_image_input( self, prompt: str, path: Optional[ str ]=None ) -> List[ Dict[ str, Any ] ]:
		"""Build multimodal interaction input.

		Purpose:
			Construct the text input and optional Base64-encoded image
			content submitted to the Gemini Interactions API.

		Args:
			prompt (str): Image generation, analysis, or editing instructions.
			path (Optional[str]): Local input image file path.

		Returns:
			List[Dict[str, Any]]: Gemini interaction input content.

		Raises:
			Error: Raised when image loading or input construction fails.
		"""
		try:
			throw_if( 'prompt', prompt )
			self.prompt = prompt
			self.file_path = path
			self.input_content = [ { 'type': 'text', 'text': self.prompt, }, ]
			if self.file_path:
				mime_type = self.get_image_mime_type( self.file_path )
				image_bytes = Path( self.file_path ).read_bytes( )
				image_data = base64.b64encode( image_bytes ).decode( 'utf-8' )
				self.input_content.append(
					{ 'type': 'image', 'data': image_data, 'mime_type': mime_type, } )
			return self.input_content
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Images'
			exception.method = 'build_image_input( self, **args ) -> List[ Dict[ str, Any ] ]'
			Logger( ).write( exception )
			raise exception

	def build_generation_config( self, temperature: Optional[ float ]=None,
		top_p: Optional[ float ]=None, max_tokens: Optional[ int ]=None ) -> Dict[ str, Any ]:
		"""Build the image generation configuration.

		Purpose:
			Construct the supported generation configuration while retaining
			the application's existing sampling arguments.

		Args:
			temperature (Optional[float]): Retained temperature setting.
			top_p (Optional[float]): Retained nucleus sampling setting.
			max_tokens (Optional[int]): Maximum generated output token count.

		Returns:
			Dict[str, Any]: Generation configuration.

		Raises:
			Error: Raised when generation configuration construction fails.
		"""
		try:
			self.temperature = temperature
			self.top_p = top_p
			self.max_tokens = max_tokens
			self.max_output_tokens = max_tokens
			self.generation_config = { }
			if self.max_output_tokens:
				self.generation_config[ 'max_output_tokens' ] = self.max_output_tokens
			return self.generation_config
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Images'
			exception.method = 'build_generation_config( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception

	def build_response_format( self, response_modalities: Optional[ str ]=None,
		image_only: bool=False, aspect: Optional[ str ]=None, resolution: Optional[ str ]=None,
		output_mime_type: Optional[ str ]=None ) -> Union[ Dict[ str, Any ], List[ Dict[ str, Any ] ] ]:
		"""Build the interaction response format.

		Purpose:
			Construct the requested text and image output specifications,
			including image encoding, resolution, and aspect ratio.

		Args:
			response_modalities (Optional[str]): Requested response selection.
			image_only (bool): Select image output by default.
			aspect (Optional[str]): Output image aspect ratio.
			resolution (Optional[str]): Output image resolution.
			output_mime_type (Optional[str]): Output image MIME type.

		Returns:
			Union[Dict[str, Any], List[Dict[str, Any]]]: Interaction response format.

		Raises:
			Error: Raised when response format construction fails.
		"""
		try:
			self.response_mode = response_modalities
			self.image_only = image_only
			self.aspect_ratio = aspect
			self.resolution = resolution
			self.size = resolution
			self.output_mime_type = output_mime_type
			self.normalize_response_modalities( response_modalities=self.response_mode,
				image_only=self.image_only, )
			formats: List[ Dict[ str, Any ] ] = [ ]
			for modality in self.response_modalities:
				response_format: Dict[ str, Any ] = { 'type': modality, }
				if modality == 'image':
					if self.output_mime_type:
						response_format[ 'mime_type' ] = self.output_mime_type
					if self.aspect_ratio:
						response_format[ 'aspect_ratio' ] = self.aspect_ratio
					if self.size:
						response_format[ 'image_size' ] = self.size
				formats.append( response_format )
			if len( formats ) == 1:
				self.response_format_value = formats[ 0 ]
			
			else:
				self.response_format_value = formats
			return self.response_format_value
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Images'
			exception.method = 'build_response_format( self, **args ) -> Union[ Dict, List ]'
			Logger( ).write( exception )
			raise exception

	def build_grounding_tools( self, grounded: bool=False,
		image_search: bool=False ) -> List[ Dict[ str, Any ] ]:
		"""Build the image grounding tools.

		Purpose:
			Construct a Google Search tool declaration containing the
			requested web and image search types.

		Args:
			grounded (bool): Enable Google Search web grounding.
			image_search (bool): Enable Google Image Search grounding.

		Returns:
			List[Dict[str, Any]]: Grounding tool definitions.

		Raises:
			Error: Raised when grounding tool construction fails.
		"""
		try:
			self.grounded = grounded
			self.image_search = image_search
			self.tool_objects = [ ]
			search_types: List[ str ] = [ ]
			if self.grounded:
				if not self.supports_search_grounding( self.model ):
					raise ValueError( 'Search grounding is unavailable for this model.' )
				search_types.append( 'web_search' )
			if self.image_search:
				if not self.supports_image_search( self.model ):
					raise ValueError( 'Image search is unavailable for this model.' )
				search_types.append( 'image_search' )
			if search_types:
				self.tool_objects.append(
					{ 'type': 'google_search', 'search_types': search_types, } )
			return self.tool_objects
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Images'
			exception.method = 'build_grounding_tools( self, *args ) -> List[ Dict[ str, Any ] ]'
			Logger( ).write( exception )
			raise exception

	def extract_image( self, interaction: interactions.Interaction ) -> Optional[ PIL.Image.Image ]:
		"""Extract the generated image.

		Purpose:
			Decode the image returned by Gemini and create an independent
			Pillow image object.

		Args:
			interaction (interactions.Interaction): Completed Gemini interaction.

		Returns:
			Optional[PIL.Image.Image]: Generated image or None.

		Raises:
			Error: Raised when image extraction or decoding fails.
		"""
		try:
			throw_if( 'interaction', interaction )
			self.interaction = interaction
			self.output_image_content = self.interaction.output_image
			if self.output_image_content is None:
				return None
			if not self.output_image_content.data:
				return None
			image_bytes = base64.b64decode( self.output_image_content.data )
			with PIL.Image.open( io.BytesIO( image_bytes ) ) as image:
				return image.copy( )
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Images'
			exception.method = 'extract_image( self, *args ) -> Optional[ PIL.Image.Image ]'
			Logger( ).write( exception )
			raise exception

	def extract_text( self, interaction: interactions.Interaction ) -> Optional[ str ]:
		"""Extract the generated text.

		Purpose:
			Retrieve the text associated with an image analysis or
			multimodal generation response.

		Args:
			interaction (interactions.Interaction): Completed Gemini interaction.

		Returns:
			Optional[str]: Generated text or None.

		Raises:
			Error: Raised when text extraction fails.
		"""
		try:
			throw_if( 'interaction', interaction )
			self.interaction = interaction
			self.output_text = ( self.interaction.output_text or '' ).strip( )
			return self.output_text or None
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Images'
			exception.method = 'extract_text( self, interaction: interactions.Interaction ) -> Optional[ str ]'
			Logger( ).write( exception )
			raise exception

	def capture_metadata( self ) -> None:
		"""Capture grounding metadata.

		Purpose:
			Collect Google Search result steps associated with the most
			recent image interaction.

		Returns:
			None: Updates grounding metadata and source collections.

		Raises:
			Error: Raised when grounding metadata extraction fails.
		"""
		try:
			self.grounding_metadata = None
			self.grounding_sources = [ ]
			if self.interaction is None:
				return
			for step in self.interaction.steps or [ ]:
				if step.type == 'google_search_result':
					self.grounding_sources.append( { 'type': step.type, 'result': step.result, } )
			if self.grounding_sources:
				self.grounding_metadata = self.grounding_sources
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Images'
			exception.method = 'capture_metadata( self ) -> None'
			Logger( ).write( exception )
			raise exception

	def execute_interaction( self, prompt: str, model: str, path: Optional[ str ]=None,
		aspect: Optional[ str ]=None, number: int=1, temperature: Optional[ float ]=None,
		top_p: Optional[ float ]=None, frequency: Optional[ float ]=None,
		presence: Optional[ float ]=None, max_tokens: Optional[ int ]=None,
		resolution: Optional[ str ]=None, instruct: Optional[ str ]=None,
		output_mime_type: Optional[ str ]=None, response_modalities: Optional[ str ]=None,
		image_only: bool=False, grounded: bool=False,
		image_search: bool=False ) -> interactions.Interaction:
		"""Execute a Gemini image interaction.

		Purpose:
			Build and submit a multimodal interaction request and retain
			the resulting provider response and grounding metadata.

		Args:
			prompt (str): Image generation, analysis, or editing instructions.
			model (str): Gemini image model identifier.
			path (Optional[str]): Local input image file path.
			aspect (Optional[str]): Requested output image aspect ratio.
			number (int): Retained image count setting.
			temperature (Optional[float]): Retained temperature setting.
			top_p (Optional[float]): Retained nucleus sampling setting.
			frequency (Optional[float]): Retained frequency penalty setting.
			presence (Optional[float]): Retained presence penalty setting.
			max_tokens (Optional[int]): Maximum number of output tokens.
			resolution (Optional[str]): Output image resolution.
			instruct (Optional[str]): System instructions.
			output_mime_type (Optional[str]): Output image MIME type.
			response_modalities (Optional[str]): Requested response selection.
			image_only (bool): Select image output by default.
			grounded (bool): Enable Google Search web grounding.
			image_search (bool): Enable Google Image Search grounding.

		Returns:
			interactions.Interaction: Completed Gemini interaction.

		Raises:
			Error: Raised when request construction or execution fails.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'model', model )
			self.prompt = prompt
			self.model = model
			self.file_path = path
			self.aspect_ratio = aspect
			self.number = number
			self.temperature = temperature
			self.top_p = top_p
			self.frequency_penalty = frequency
			self.presence_penalty = presence
			self.max_tokens = max_tokens
			self.resolution = resolution
			self.size = resolution
			self.instructions = instruct
			self.output_mime_type = output_mime_type
			self.response_mode = response_modalities
			self.image_only = image_only
			self.grounded = grounded
			self.image_search = image_search
			self.build_image_input( prompt=self.prompt, path=self.file_path, )
			self.build_generation_config( temperature=self.temperature, top_p=self.top_p,
				max_tokens=self.max_tokens, )
			self.build_response_format( response_modalities=self.response_mode,
				image_only=self.image_only, aspect=self.aspect_ratio, resolution=self.resolution,
				output_mime_type=self.output_mime_type, )
			self.build_grounding_tools( grounded=self.grounded, image_search=self.image_search, )
			self.client = genai.Client( vertexai=False, api_key=self.api_key,
				http_options=self.http_options, )
			self.request = { 'model': self.model, 'input': self.input_content,
				'response_format': self.response_format_value, 'store': False, }
			if self.instructions:
				self.request[ 'system_instruction' ] = self.instructions
			if self.generation_config:
				self.request[ 'generation_config' ] = self.generation_config
			if self.tool_objects:
				self.request[ 'tools' ] = self.tool_objects
			self.interaction = self.client.interactions.create( **self.request )
			self.response = self.interaction
			self.content_response = self.interaction
			self.image_response = self.interaction
			self.output_text = ''
			self.output_image_content = None
			self.capture_metadata( )
			return self.interaction
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Images'
			exception.method = 'execute_interaction( self, **args ) -> interactions.Interaction'
			Logger( ).write( exception )
			raise exception

	def get_first_image( self ) -> Optional[ PIL.Image.Image ]:
		"""Get the generated image.

		Purpose:
			Retrieve the generated image from the most recent interaction.

		Returns:
			Optional[PIL.Image.Image]: Generated image or None.

		Raises:
			Error: Raised when image retrieval fails.
		"""
		try:
			if self.interaction is None:
				return None

			return self.extract_image( self.interaction )
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Images'
			exception.method = 'get_first_image( self ) -> Optional[ PIL.Image.Image ]'
			Logger( ).write( exception )
			raise exception

	def get_output_text( self ) -> Optional[ str ]:
		"""Get the generated text.

		Purpose:
			Retrieve the textual output associated with the most recent
			image interaction.

		Returns:
			Optional[str]: Generated text or None.

		Raises:
			Error: Raised when text retrieval fails.
		"""
		try:
			if self.interaction is None:
				return None

			return self.extract_text( self.interaction )
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Images'
			exception.method = 'get_output_text( self ) -> Optional[ str ]'
			Logger( ).write( exception )
			raise exception

	def generate( self, prompt: str, model: str='gemini-3.1-flash-image',
		aspect: Optional[ str ]=None, number: int=1, temperature: Optional[ float ]=None,
		top_p: Optional[ float ]=None, frequency: Optional[ float ]=None,
		presence: Optional[ float ]=None, max_tokens: Optional[ int ]=None,
		resolution: Optional[ str ]=None, instruct: Optional[ str ]=None,
		output_mime_type: Optional[ str ]=None, response_modalities: Optional[ str ]=None,
		grounded: bool=False, image_search: bool=False ) -> Optional[ PIL.Image.Image ]:
		"""Generate an image from a text prompt.

		Purpose:
			Submit a text-to-image interaction and return the generated
			image as a Pillow image object.

		Args:
			prompt (str): Description of the image to generate.
			model (str): Gemini image model identifier.
			aspect (Optional[str]): Requested image aspect ratio.
			number (int): Retained image count setting.
			temperature (Optional[float]): Retained temperature setting.
			top_p (Optional[float]): Retained nucleus sampling setting.
			frequency (Optional[float]): Retained frequency penalty setting.
			presence (Optional[float]): Retained presence penalty setting.
			max_tokens (Optional[int]): Maximum generated output token count.
			resolution (Optional[str]): Requested image resolution.
			instruct (Optional[str]): System instructions.
			output_mime_type (Optional[str]): Generated image MIME type.
			response_modalities (Optional[str]): Requested response selection.
			grounded (bool): Enable Google Search web grounding.
			image_search (bool): Enable Google Image Search grounding.

		Returns:
			Optional[PIL.Image.Image]: Generated image or None.

		Raises:
			Error: Raised when image generation fails.
		"""
		try:
			throw_if( 'prompt', prompt )
			self.prompt = prompt
			self.model = model
			self.aspect_ratio = aspect
			self.number = number
			self.temperature = temperature
			self.top_p = top_p
			self.frequency_penalty = frequency
			self.presence_penalty = presence
			self.max_tokens = max_tokens
			self.resolution = resolution
			self.size = resolution
			self.instructions = instruct
			self.output_mime_type = output_mime_type
			self.response_mode = response_modalities
			self.grounded = grounded
			self.image_search = image_search
			self.execute_interaction( prompt=self.prompt, model=self.model, path=None,
				aspect=self.aspect_ratio, number=self.number, temperature=self.temperature,
				top_p=self.top_p, frequency=self.frequency_penalty, presence=self.presence_penalty,
				max_tokens=self.max_tokens, resolution=self.resolution, instruct=self.instructions,
				output_mime_type=self.output_mime_type, response_modalities=self.response_mode,
				image_only=True, grounded=self.grounded, image_search=self.image_search, )

			return self.extract_image( self.interaction )
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Images'
			exception.method = "generate( self, **args ) -> Optional[ PIL.Image.Image ]"
			Logger( ).write( exception )
			raise exception

	def analyze( self, prompt: str, path: str, model: str='gemini-3.1-flash-image',
		aspect: Optional[ str ]=None, number: int=1, temperature: Optional[ float ]=None,
		top_p: Optional[ float ]=None, frequency: Optional[ float ]=None,
		presence: Optional[ float ]=None, max_tokens: Optional[ int ]=None,
		resolution: Optional[ str ]=None, instruct: Optional[ str ]=None,
		output_mime_type: Optional[ str ]=None, response_modalities: Optional[ str ]=None,
		grounded: bool=False, image_search: bool=False ) -> Optional[ str ]:
		"""Analyze an existing image.

		Purpose:
			Submit an image and accompanying prompt to Gemini and return
			the generated textual analysis.

		Args:
			prompt (str): Instructions describing the requested analysis.
			path (str): Local input image file path.
			model (str): Gemini image model identifier.
			aspect (Optional[str]): Requested output image aspect ratio.
			number (int): Retained image count setting.
			temperature (Optional[float]): Retained temperature setting.
			top_p (Optional[float]): Retained nucleus sampling setting.
			frequency (Optional[float]): Retained frequency penalty setting.
			presence (Optional[float]): Retained presence penalty setting.
			max_tokens (Optional[int]): Maximum number of output tokens.
			resolution (Optional[str]): Requested output image resolution.
			instruct (Optional[str]): System instructions.
			output_mime_type (Optional[str]): Output image MIME type.
			response_modalities (Optional[str]): Requested response selection.
			grounded (bool): Enable Google Search web grounding.
			image_search (bool): Enable Google Image Search grounding.

		Returns:
			Optional[str]: Generated image analysis or None.

		Raises:
			Error: Raised when image analysis fails.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'path', path )
			self.prompt = prompt
			self.file_path = path
			self.model = model
			self.aspect_ratio = aspect
			self.number = number
			self.temperature = temperature
			self.top_p = top_p
			self.frequency_penalty = frequency
			self.presence_penalty = presence
			self.max_tokens = max_tokens
			self.resolution = resolution
			self.size = resolution
			self.instructions = instruct
			self.output_mime_type = output_mime_type
			self.response_mode = response_modalities
			self.grounded = grounded
			self.image_search = image_search
			self.execute_interaction( prompt=self.prompt, model=self.model, path=self.file_path,
				aspect=self.aspect_ratio, number=self.number, temperature=self.temperature,
				top_p=self.top_p, frequency=self.frequency_penalty, presence=self.presence_penalty,
				max_tokens=self.max_tokens, resolution=self.resolution, instruct=self.instructions,
				output_mime_type=self.output_mime_type, response_modalities=self.response_mode,
				image_only=False, grounded=self.grounded, image_search=self.image_search, )
			return self.extract_text( self.interaction )

		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Images'
			exception.method = "analyze( self, **args ) -> Optional[ str ]"
			Logger( ).write( exception )
			raise exception

	def edit( self, prompt: str, path: str, model: str='gemini-3.1-flash-image',
		aspect: Optional[ str ]=None, number: int=1, temperature: Optional[ float ]=None,
		top_p: Optional[ float ]=None, frequency: Optional[ float ]=None,
		presence: Optional[ float ]=None, max_tokens: Optional[ int ]=None,
		resolution: Optional[ str ]=None, instruct: Optional[ str ]=None,
		output_mime_type: Optional[ str ]=None, response_modalities: Optional[ str ]=None,
		grounded: bool=False, image_search: bool=False ) -> Optional[ PIL.Image.Image ]:
		"""Edit an existing image.

		Purpose:
			Submit a local image and editing instructions to Gemini and
			return the resulting image as a Pillow image object.

		Args:
			prompt (str): Instructions describing the requested image edits.
			path (str): Local input image file path.
			model (str): Gemini image model identifier.
			aspect (Optional[str]): Requested output image aspect ratio.
			number (int): Retained image count setting.
			temperature (Optional[float]): Retained temperature setting.
			top_p (Optional[float]): Retained nucleus sampling setting.
			frequency (Optional[float]): Retained frequency penalty setting.
			presence (Optional[float]): Retained presence penalty setting.
			max_tokens (Optional[int]): Maximum number of output tokens.
			resolution (Optional[str]): Requested output image resolution.
			instruct (Optional[str]): System instructions.
			output_mime_type (Optional[str]): Generated image MIME type.
			response_modalities (Optional[str]): Requested response selection.
			grounded (bool): Enable Google Search web grounding.
			image_search (bool): Enable Google Image Search grounding.

		Returns:
			Optional[PIL.Image.Image]: Edited image or None.

		Raises:
			Error: Raised when image editing fails.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'path', path )
			self.prompt = prompt
			self.file_path = path
			self.model = model
			self.aspect_ratio = aspect
			self.number = number
			self.temperature = temperature
			self.top_p = top_p
			self.frequency_penalty = frequency
			self.presence_penalty = presence
			self.max_tokens = max_tokens
			self.resolution = resolution
			self.size = resolution
			self.instructions = instruct
			self.output_mime_type = output_mime_type
			self.response_mode = response_modalities
			self.grounded = grounded
			self.image_search = image_search
			self.execute_interaction( prompt=self.prompt, model=self.model, path=self.file_path,
				aspect=self.aspect_ratio, number=self.number, temperature=self.temperature,
				top_p=self.top_p, frequency=self.frequency_penalty, presence=self.presence_penalty,
				max_tokens=self.max_tokens, resolution=self.resolution, instruct=self.instructions,
				output_mime_type=self.output_mime_type, response_modalities=self.response_mode,
				image_only=True, grounded=self.grounded, image_search=self.image_search, )

			return self.extract_image( self.interaction )
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Images'
			exception.method = "edit( self, **args ) -> Optional[ PIL.Image.Image ]"
			Logger( ).write( exception )
			raise exception

class Embeddings( Gemini ):
	"""Gemini embedding wrapper.

	Purpose:
		Creates numerical vector representations of text through the Gemini embeddings API.
		The class validates and normalizes text input, builds provider-supported embedding
		configuration, executes the specialized ``models.embed_content()`` operation, and
		extracts vectors from the returned embedding response.

	Attributes:
		client (Optional[genai.Client]): Active Google Gen AI client.
		response (Optional[EmbedContentResponse]): Most recent embedding response.
		embedding (Optional[Union[List[float], List[List[float]]]]): Latest validated result.
		embeddings (Optional[List[List[float]]]): Extracted embedding vectors.
		encoding_format (str): Application-facing embedding encoding selection.
		dimensions (Optional[int]): Output size from 128 to 3072, or 0 for the model default.
		task_type (Optional[str]): Embedding task type.
		title (Optional[str]): Retrieval-document title.
		embedding_config (Optional[EmbedContentConfig]): Embedding request configuration.
		contents (Optional[Union[str, List[str], List[Content]]]): Model-specific input documents.
		input_text (Optional[str | List[str]]): Original normalized text input.
		config_values (Dict[str, Any]): Embedding configuration arguments.
	"""
	
	client: Optional[ genai.Client ]
	response: Optional[ EmbedContentResponse ]
	embedding: Optional[ Union[ List[ float ], List[ List[ float ] ] ] ]
	embeddings: Optional[ List[ List[ float ] ] ]
	encoding_format: str
	dimensions: Optional[ int ]
	task_type: Optional[ str ]
	title: Optional[ str ]
	embedding_config: Optional[ EmbedContentConfig ]
	contents: Optional[ Union[ str, List[ str ], List[ Content ] ] ]
	input_text: Optional[ Union[ str, List[ str ] ] ]
	config_values: Dict[ str, Any ]
	
	def __init__( self, model: str='gemini-embedding-2' ) -> None:
		"""Initialize the embeddings wrapper.

		Purpose:
			Initializes the embedding model, request configuration, input state, response state,
			and extracted-vector placeholders. The constructor performs local assignment only.

		Args:
			model (str): Default Gemini embedding model. Defaults to ``'gemini-embedding-2'``.

		Returns:
			None: This method initializes object state through side effects.
		"""
		super( ).__init__( )
		self.model = model
		self.client = None
		self.response = None
		self.embedding = None
		self.embeddings = None
		self.encoding_format = 'float'
		self.dimensions = None
		self.task_type = None
		self.title = None
		self.embedding_config = None
		self.contents = None
		self.input_text = None
		self.config_values = { }

	@property
	def model_options( self ) -> List[ str ]:
		"""Return supported Gemini embedding models.

		Purpose:
			Provides the active embedding model identifiers exposed by the Jeni Embeddings mode.

		Returns:
			List[str]: Supported Gemini embedding model identifiers.
		"""
		return [ 'gemini-embedding-2', 'gemini-embedding-001' ]
	
	@property
	def encoding_options( self ) -> List[ str ]:
		"""Return supported embedding encodings.

		Purpose:
			Provides the native numerical encoding returned by the Gemini embeddings API.

		Returns:
			List[str]: Supported embedding encoding values.
		"""
		return [ 'float' ]
	
	@property
	def task_options( self ) -> List[ str ]:
		"""Return supported embedding task types.

		Purpose:
			Provides the embedding task types accepted for text embedding requests.

		Returns:
			List[str]: Supported embedding task types.
		"""
		return [ '', 'RETRIEVAL_QUERY', 'RETRIEVAL_DOCUMENT', 'SEMANTIC_SIMILARITY',
			'CLASSIFICATION', 'CLUSTERING', 'QUESTION_ANSWERING', 'FACT_VERIFICATION',
			'CODE_RETRIEVAL_QUERY', ]
	
	def normalize_dimensions( self, dimensions: int=0 ) -> Optional[ int ]:
		"""Normalize the requested output dimensionality.

		Purpose:
			Converts a zero-valued UI selection into an omitted provider setting and validates
			positive dimensionality values against the range exposed by the application.

		Args:
			dimensions (int): Output size from 128 to 3072, or 0 for the model default.

		Returns:
			Optional[int]: Positive output dimensionality, or None when omitted.

		Raises:
			Error: Raised when dimensionality validation fails.
		"""
		try:
			throw_if( 'dimensions', dimensions )
			if type( dimensions ) is not int or (dimensions != 0 and not 128 <= dimensions <= 3072):
				raise ValueError( 'Dimensions must be 0 (default) or an integer from 128 to 3072.' )
			self.dimensions = dimensions or None
			return self.dimensions
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Embeddings'
			exception.method = 'normalize_dimensions( self, dimensions: int=0 ) -> Optional[ int ]'
			Logger( ).write( exception )
			raise exception
	
	def normalize_contents( self, text: Union[ str, List[ str ] ] ) -> Union[ str, List[ str ] ]:
		"""Normalize embedding input.

		Purpose:
			Rejects blank values while preserving whether the caller supplied one string or a
			list of independent strings.

		Args:
			text (Union[str, List[str]]): Text or text values to embed.

		Returns:
			str | List[str]: Normalized embedding input.

		Raises:
			Error: Raised when input validation or normalization fails.
		"""
		try:
			throw_if( 'text', text )
			self.input_text = text
			self.contents = self.input_text
			return self.contents
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Embeddings'
			exception.method = 'normalize_contents( self, text: Union[ str, List[ str ] ] ) -> Union[ str, List[ str ] ]'
			Logger( ).write( exception )
			raise exception
	
	def build_embedding_config( self, model: str, dimensions: int=0, task_type: str='', title: str='' ) -> EmbedContentConfig:
		"""Build the embedding request configuration.

		Purpose:
			Constructs the provider configuration from output dimensionality, task type, and
			retrieval-document title settings supported by the selected embedding model.

		Args:
			model (str): Gemini embedding model identifier.
			dimensions (int): Output size from 128 to 3072, or 0 for the model default.
			task_type (str): Optional embedding task type. Defaults to ``''``.
			title (str): Optional retrieval-document title. Defaults to ``''``.

		Returns:
			EmbedContentConfig: Provider embedding configuration.

		Raises:
			Error: Raised when validation or configuration construction fails.
		"""
		try:
			throw_if( 'model', model )
			if model != model.strip( ):
				raise ValueError( 'model contains surrounding whitespace.' )
			if model not in self.model_options or task_type not in self.task_options:
				raise ValueError( 'Unsupported embedding model or task.' )
			if not isinstance( title, str ) or (title and task_type != 'RETRIEVAL_DOCUMENT'):
				raise ValueError( 'A title requires a retrieval document.' )
			throw_if( 'dimensions', dimensions )
			if type( dimensions ) is not int or ( dimensions and not 128 <= dimensions <= 3072 ):
				raise ValueError( 'Dimensions must be 0 or an integer from 128 to 3072.' )
			self.dimensions = dimensions or None
			self.model = model
			self.task_type = task_type
			self.title = title
			self.config_values = { }
			if self.dimensions is not None:
				self.config_values[ 'output_dimensionality' ] = self.dimensions
			
			if self.model == 'gemini-embedding-001' and self.task_type:
				self.config_values[ 'task_type' ] = self.task_type
			
			if self.model == 'gemini-embedding-001' and self.title and self.task_type == 'RETRIEVAL_DOCUMENT':
				self.config_values[ 'title' ] = self.title
			
			self.embedding_config = EmbedContentConfig( **self.config_values )
			return self.embedding_config
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Embeddings'
			exception.method = "build_embedding_config( self, model: str, dimensions: int=0, task_type: str='', title: str='' ) -> EmbedContentConfig"
			Logger( ).write( exception )
			raise exception
	
	def extract_embeddings( self ) -> Union[ List[ float ], List[ List[ float ] ] ]:
		"""Extract vectors from the embedding response.

		Purpose:
			Converts SDK embedding objects into ordinary lists of floating-point values and
			preserves the single-vector return shape for a single string input.

		Returns:
			Union[List[float], List[List[float]]]: Extracted embedding vector or vectors.

		Raises:
			Error: Raised when response extraction fails.
		"""
		try:
			if self.response is None or not self.response.embeddings:
				raise ValueError( 'No embeddings returned.' )
			response_embeddings = self.response.embeddings
			expected = len( self.input_text ) if isinstance( self.input_text, list ) else 1
			if len( response_embeddings ) != expected:
				raise ValueError( 'Gemini must return one vector per input.' )
			vectors = [ ]
			for item in response_embeddings:
				values = item.values
				if not values or len( values ) != (self.dimensions or 3072):
					raise ValueError( 'Unexpected embedding dimension.' )
				if not all( type( value ) in (float, int) and math.isfinite( value ) for value in values ):
					raise ValueError( 'A vector contains invalid coordinates.' )
				vectors.append( values )
			self.embeddings = vectors
			self.embedding = self.embeddings if isinstance( self.input_text, list ) else self.embeddings[ 0 ]
			return self.embedding
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Embeddings'
			exception.method = 'extract_embeddings( self ) -> Union[ List[ float ], List[ List[ float ] ] ]'
			Logger( ).write( exception )
			raise exception
	
	def create( self, text: Union[ str, List[ str ] ], model: str='gemini-embedding-2', dimensions: int=0, task_type: str='', title: str='', encoding_format: str='float' ) -> Union[ List[ float ], List[ List[ float ] ] ]:
		"""Create text embeddings.

		Purpose:
			Validates and normalizes text input, constructs the provider configuration, executes
			the specialized Gemini embeddings operation, and returns the extracted vector data.

		Args:
			text (Union[str, List[str]]): Text or independent text values to embed.
			model (str): Gemini embedding model identifier. Defaults to ``'gemini-embedding-2'``.
			dimensions (int): Output size from 128 to 3072, or 0 for the model default.
			task_type (str): Optional embedding task type. Defaults to ``''``.
			title (str): Optional retrieval-document title. Defaults to ``''``.
			encoding_format (str): Application-facing encoding selection. Defaults to ``'float'``.

		Returns:
			Union[List[float], List[List[float]]]: Generated embedding vector or vectors.

		Raises:
			Error: Raised when validation, provider execution, or extraction fails.
		"""
		try:
			throw_if( 'model', model )
			if model != model.strip( ):
				raise ValueError( 'model contains surrounding whitespace.' )
			if encoding_format != 'float':
				raise ValueError( 'The Gemini embeddings API returns float vectors only.' )
			if model not in self.model_options or task_type not in self.task_options:
				raise ValueError( 'Unsupported embedding model or task.' )
			if not isinstance( title, str ) or ( title and task_type != 'RETRIEVAL_DOCUMENT' ):
				raise ValueError( 'A title requires a retrieval document.' )
			throw_if( 'dimensions', dimensions )
			if type( dimensions ) is not int or ( dimensions and not 128 <= dimensions <= 3072 ):
				raise ValueError( 'Dimensions must be 0 or an integer from 128 to 3072.' )
			
			self.normalize_contents( text )
			self.encoding_format = encoding_format
			self.model = model
			self.dimensions = dimensions
			self.task_type = task_type
			self.title = title
			self.embedding_config = self.build_embedding_config( model=self.model, dimensions=self.dimensions, task_type=self.task_type, title=self.title )
			if self.model == 'gemini-embedding-2':
				tasks = { 'RETRIEVAL_QUERY': 'search result', 'QUESTION_ANSWERING': 'question answering',
					'FACT_VERIFICATION': 'fact checking', 'CODE_RETRIEVAL_QUERY': 'code retrieval',
					'CLASSIFICATION': 'classification', 'CLUSTERING': 'clustering',
					'SEMANTIC_SIMILARITY': 'sentence similarity' }
				chunks = self.contents if isinstance( self.contents, list ) else [ self.contents ]
				self.contents = [ ]
				for chunk in chunks:
					if self.task_type == 'RETRIEVAL_DOCUMENT':
						chunk = f"title: {self.title or 'none'} | text: {chunk}"
					elif self.task_type:
						chunk = f'task: {tasks[ self.task_type ]} | query: {chunk}'
					self.contents.append( Content( parts=[ Part( text=chunk ) ] ) )
			throw_if( 'api_key', self.api_key )
			if self.api_key != self.api_key.strip( ):
				raise ValueError( 'api_key contains surrounding whitespace.' )
			
			self.client = genai.Client( vertexai=False, api_key=self.api_key )
			self.response = self.client.models.embed_content( model=self.model,
				contents=self.contents, config=self.embedding_config )
			
			return self.extract_embeddings( )
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Embeddings'
			exception.method = "create( self, text: Union[ str, List[ str ] ], model: str='gemini-embedding-2', dimensions: int=0, task_type: str='', title: str='', encoding_format: str='float' ) -> Union[ List[ float ], List[ List[ float ] ] ]"
			Logger( ).write( exception )
			raise exception

class TTS( Gemini ):
	"""Gemini text-to-speech wrapper.

	Purpose:
		Converts text into single-speaker audio through the Gemini Interactions API. The class
		builds controllable speech prompts, applies the selected prebuilt voice, retrieves PCM
		audio from the completed Interaction, wraps the PCM data in a WAV container, and
		optionally writes the generated audio to disk.

	Attributes:
		client (Optional[genai.Client]): Active Gemini SDK client.
		http_options (HttpOptions): Gemini client HTTP configuration.
		speed (Optional[float]): Requested speech-rate control.
		voice (Optional[str]): Selected prebuilt Gemini voice.
		response (Optional[interactions.Interaction]): Most recent Gemini Interaction.
		interaction (Optional[interactions.Interaction]): Most recent Gemini Interaction.
		audio_path (Optional[str]): Optional output WAV path.
		response_format (Optional[str]): Application-facing audio format.
		input_text (Optional[str]): Complete text and performance instruction sent to Gemini.
		audio_bytes (Optional[bytes]): Generated WAV audio.
		pcm_bytes (Optional[bytes]): Raw PCM audio returned by Gemini.
		generation_config (Dict[str, Any]): Interactions speech-generation configuration.
		channel_count (Optional[int]): Audio channels.
		pcm_data (Optional[bytes]): PCM samples for WAV encoding.
		sample_rate (Optional[int]): Samples per second.
		sample_width (Optional[int]): Bytes per sample.
		text (Optional[str]): Text supplied for synthesis.
	"""
	
	client: Optional[ genai.Client ]
	http_options: HttpOptions
	speed: Optional[ float ]
	voice: Optional[ str ]
	response: Optional[ interactions.Interaction ]
	interaction: Optional[ interactions.Interaction ]
	audio_path: Optional[ str ]
	response_format: Optional[ str ]
	input_text: Optional[ str ]
	audio_bytes: Optional[ bytes ]
	pcm_bytes: Optional[ bytes ]
	generation_config: Dict[ str, Any ]
	channel_count: Optional[ int ]
	pcm_data: Optional[ bytes ]
	sample_rate: Optional[ int ]
	sample_width: Optional[ int ]
	text: Optional[ str ]
	
	def __init__( self, model: str='gemini-3.8-flash-tts' ) -> None:
		"""Initialize the TTS wrapper.

		Purpose:
			Initializes model configuration, speech settings, request state, and audio-output
			placeholders. The constructor performs local state assignment only and does not
			create a provider client or submit a request.

		Args:
			model (str): Default Gemini text-to-speech model. Defaults to ``'gemini-3.8-flash-tts'``.

		Returns:
			None: This method initializes object state through side effects.
		"""
		super( ).__init__( )
		self.model = model
		self.api_version = 'v1beta'
		self.http_options = types.HttpOptions( api_version=self.api_version )
		self.client = None
		self.number = None
		self.temperature = None
		self.top_p = None
		self.frequency_penalty = None
		self.presence_penalty = None
		self.max_tokens = None
		self.instructions = None
		self.voice = None
		self.speed = None
		self.response = None
		self.interaction = None
		self.response_format = None
		self.audio_path = None
		self.input_text = None
		self.audio_bytes = None
		self.pcm_bytes = None
		self.generation_config = { }
		self.response_modalities = [ 'audio' ]
		self.channel_count = None
		self.pcm_data = None
		self.sample_rate = None
		self.sample_width = None
		self.text = None
	
	@property
	def model_options( self ) -> List[ str ]:
		"""Return supported Gemini text-to-speech models.

		Purpose:
			Provides the Gemini TTS model identifiers exposed by the Jeni Audio mode.

		Returns:
			List[str]: Supported Gemini text-to-speech model identifiers.
		"""
		return [ 'gemini-3.8-flash-tts', 'gemini-3.8-flash-lite-tts' ]
	
	@property
	def format_options( self ) -> List[ str ]:
		"""Return supported application audio formats.

		Purpose:
			Provides the local WAV output format supported by the Jeni Audio mode.

		Returns:
			List[str]: Supported application audio formats.
		"""
		return [ 'audio/wav', ]
	
	@property
	def voice_options( self ) -> List[ str ]:
		"""Return supported prebuilt Gemini voices.

		Purpose:
			Provides the prebuilt single-speaker voices exposed by the Jeni Audio controls.

		Returns:
			List[str]: Supported Gemini prebuilt voice names.
		"""
		return [ 'Achernar', 'Achird', 'Algenib', 'Algieba', 'Alnilam', 'Aoede', 'Autonoe',
			'Callirrhoe', 'Charon', 'Despina', 'Enceladus', 'Erinome', 'Fenrir', 'Gacrux',
			'Iapetus', 'Kore', 'Laomedeia', 'Leda', 'Orus', 'Puck', 'Pulcherrima', 'Rasalgethi',
			'Sadachbia', 'Sadaltager', 'Schedar', 'Sulafat', 'Umbriel', 'Vindemiatrix', 'Zephyr',
			'Zubenelgenubi', ]
	
	def to_wave_bytes( self, pcm_data: bytes, rate: int=24000, channels: int=1, sample_width: int=2 ) -> bytes:
		"""Wrap PCM audio in a WAV container.

		Purpose:
			Writes raw Gemini PCM output into an in-memory WAV file using the channel count,
			sampling rate, and sample width documented for Gemini TTS output.

		Args:
			pcm_data (bytes): Raw PCM audio.
			rate (int): Audio sample rate in hertz. Defaults to ``24000``.
			channels (int): Audio channel count. Defaults to ``1``.
			sample_width (int): Sample width in bytes. Defaults to ``2``.

		Returns:
			bytes: Complete WAV file bytes.

		Raises:
			Error: Raised when validation or WAV encoding fails.
		"""
		try:
			throw_if( 'pcm_data', pcm_data )
			throw_if( 'rate', rate )
			if isinstance( rate, bool ):
				raise ValueError( 'rate must be a finite number.' )
			if rate < 1:
				raise ValueError( 'rate must be at least 1.' )
			throw_if( 'channels', channels )
			if isinstance( channels, bool ):
				raise ValueError( 'channels must be a finite number.' )
			if channels < 1:
				raise ValueError( 'channels must be at least 1.' )
			throw_if( 'sample_width', sample_width )
			if isinstance( sample_width, bool ):
				raise ValueError( 'sample_width must be a finite number.' )
			if sample_width < 1:
				raise ValueError( 'sample_width must be at least 1.' )
			if sample_width > 4:
				raise ValueError( 'sample_width cannot exceed 4.' )
			self.pcm_data = pcm_data
			self.sample_rate = rate
			self.channel_count = channels
			self.sample_width = sample_width
			with io.BytesIO( ) as buffer:
				with wave.open( buffer, 'wb' ) as wave_file:
					wave_file.setnchannels( self.channel_count )
					wave_file.setsampwidth( self.sample_width )
					wave_file.setframerate( self.sample_rate )
					wave_file.writeframes( self.pcm_data )
				
				return buffer.getvalue( )
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'TTS'
			exception.method = 'to_wave_bytes( self, pcm_data: bytes, rate: int=24000, channels: int=1, sample_width: int=2 ) -> bytes'
			Logger( ).write( exception )
			raise exception
	
	def normalize_voice( self, voice: Optional[ str ]=None ) -> str:
		"""Normalize the selected Gemini voice.

		Purpose:
			Uses Kore only when the caller omits the voice. Rejects unknown identifiers.

		Args:
			voice (Optional[str]): Candidate Gemini voice name. Defaults to ``None``.

		Returns:
			str: Supported Gemini voice name.

		Raises:
			Error: Raised when voice normalization fails.
		"""
		try:
			active_voice = 'Kore' if voice is None else voice
			if active_voice not in self.voice_options:
				raise ValueError( 'Unsupported Gemini voice.' )
			self.voice = active_voice
			return self.voice
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'TTS'
			exception.method = 'normalize_voice( self, voice: Optional[ str ]=None ) -> str'
			Logger( ).write( exception )
			raise exception
	
	def normalize_tts_prompt( self, text: str, speed: Optional[ float ]=None, instruct: Optional[ str ]=None ) -> str:
		"""Build the controllable TTS prompt.

		Purpose:
			Combines optional system-style performance instructions, speech-rate guidance, and
			the exact source text into the single text input accepted by Gemini TTS models.

		Args:
			text (str): Text to synthesize.
			speed (Optional[float]): Relative speech-rate control. Defaults to ``None``.
			instruct (Optional[str]): Optional performance instruction. Defaults to ``None``.

		Returns:
			str: Complete Gemini TTS prompt.

		Raises:
			Error: Raised when validation or prompt construction fails.
		"""
		try:
			throw_if( 'speech text', text )
			if instruct is not None and instruct != '':
				throw_if( 'instruct', instruct )
			if speed is not None:
				throw_if( 'speed', speed )
				if isinstance( speed, bool ) or (isinstance( speed, float ) and not math.isfinite( speed )):
					raise ValueError( 'speed must be a finite number.' )
				if speed < 0:
					raise ValueError( 'speed must be at least 0.' )
			self.text = text
			self.speed = speed
			self.instructions = instruct
			prompt_parts: List[ str ] = [ ]
			if self.instructions is not None and self.instructions != '':
				prompt_parts.append( self.instructions )
			
			if self.speed is not None:
				if self.speed < 0.9:
					prompt_parts.append( 'Read the following text slowly and clearly.' )
				
				elif self.speed > 1.1:
					prompt_parts.append(
						'Read the following text at a faster, energetic pace.' )
			
			prompt_parts.append( self.text )
			self.input_text = '\n\n'.join( prompt_parts )
			return self.input_text
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'TTS'
			exception.method = 'normalize_tts_prompt( self, text: str, speed: Optional[ float ]=None, instruct: Optional[ str ]=None ) -> str'
			Logger( ).write( exception )
			raise exception
	
	def build_generation_config( self, voice: str, temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, max_tokens: Optional[ int ]=None ) -> Dict[ str, Any ]:
		"""Build the Interactions speech-generation configuration.

		Purpose:
			Constructs the single-speaker speech configuration and adds supported inference
			settings without submitting legacy Generate Content configuration objects.

		Args:
			voice (str): Supported Gemini voice name.
			temperature (Optional[float]): Sampling temperature from 0 to 2. Defaults to ``None``.
			top_p (Optional[float]): Top-p sampling value from 0 to 1. Defaults to ``None``.
			max_tokens (Optional[int]): Nonnegative output-token limit. Zero omits the limit. Defaults to ``None``.

		Returns:
			Dict[str, Any]: Interactions generation configuration.

		Raises:
			Error: Raised when validation or configuration construction fails.
		"""
		try:
			throw_if( 'voice', voice )
			if voice != voice.strip( ):
				raise ValueError( 'voice contains surrounding whitespace.' )
			if temperature is not None and ( type( temperature ) not in ( int, float ) or not 0 <= temperature <= 2 ):
				raise ValueError( 'Temperature must be between 0 and 2.' )
			if top_p is not None and ( type( top_p ) not in ( int, float ) or not 0 <= top_p <= 1 ):
				raise ValueError( 'Top P must be between 0 and 1.' )
			if max_tokens is not None and ( type( max_tokens ) is not int or max_tokens < 0 ):
				raise ValueError( 'Expected a nonnegative integer token limit.' )
			if voice not in self.voice_options:
				raise ValueError( 'Unsupported Gemini voice.' )
			self.temperature = temperature
			self.top_p = top_p
			self.max_tokens = max_tokens
			self.generation_config = self.sampling_config( )
			self.voice = voice
			self.generation_config[ 'speech_config' ] = [ { 'voice': self.voice } ]
			return self.generation_config
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'TTS'
			exception.method = 'build_generation_config( self, voice: str, temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, max_tokens: Optional[ int ]=None ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception
	
	def create_speech( self, text: str, filepath: Optional[ str ]=None, model: str='gemini-3.8-flash-tts', format: str='audio/wav', speed: Optional[ float ]=None, voice: Optional[ str ]=None, frequency: Optional[ float ]=None, presense: Optional[ float ]=None, max_tokens: Optional[ int ]=None, instruct: Optional[ str ]=None, temperature: Optional[ float ]=None, top_p: Optional[ float ]=None ) -> Union[ bytes, str ]:
		"""Generate speech through the Gemini Interactions API.

		Purpose:
			Builds the controllable TTS prompt, submits an audio-only Interaction, decodes the
			returned base64 PCM audio, wraps it in a WAV container, and returns the WAV bytes or
			the path written by the method.

		Args:
			text (str): Text to synthesize.
			filepath (Optional[str]): Optional output WAV path. Defaults to ``None``.
			model (str): Gemini text-to-speech model. Defaults to ``'gemini-3.8-flash-tts'``.
			format (str): Application-facing audio format. Defaults to ``'audio/wav'``.
			speed (Optional[float]): Relative speech-rate control. Defaults to ``None``.
			voice (Optional[str]): Prebuilt Gemini voice. Defaults to ``None``.
			frequency (Optional[float]): Frequency penalty retained for UI compatibility. Defaults to ``None``.
			presense (Optional[float]): Presence penalty retained for UI compatibility. Defaults to ``None``.
			max_tokens (Optional[int]): Nonnegative output-token limit. Zero omits the limit. Defaults to ``None``.
			instruct (Optional[str]): Optional speech-performance instruction. Defaults to ``None``.
			temperature (Optional[float]): Sampling temperature from 0 to 2. Defaults to ``None``.
			top_p (Optional[float]): Top-p sampling value from 0 to 1. Defaults to ``None``.

		Returns:
			Union[bytes, str]: WAV bytes when no path is supplied, or the written file path.

		Raises:
			Error: Raised when validation, request execution, decoding, or file writing fails.
		"""
		try:
			throw_if( 'speech text', text )
			if format not in self.format_options:
				raise ValueError( 'Gemini TTS wrapper supports WAV output only.' )
			if model not in self.model_options:
				raise ValueError( f'Unsupported Gemini TTS model: {model}' )
			if speed is not None and ( type( speed ) not in ( int, float ) or not math.isfinite( speed ) or speed < 0 ):
				raise ValueError( 'Expected a nonnegative speech speed.' )
			if voice is not None and voice not in self.voice_options:
				raise ValueError( 'Unsupported Gemini voice.' )
			if temperature is not None and ( type( temperature ) not in ( int, float ) or not 0 <= temperature <= 2 ):
				raise ValueError( 'Temperature must be between 0 and 2.' )
			if top_p is not None and ( type( top_p ) not in ( int, float ) or not 0 <= top_p <= 1 ):
				raise ValueError( 'Top P must be between 0 and 1.' )
			if max_tokens is not None and ( type( max_tokens ) is not int or max_tokens < 0 ):
				raise ValueError( 'Expected a nonnegative token limit.' )
			self.text = text
			if filepath is not None:
				throw_if( 'filepath', filepath )
				if filepath != filepath.strip( ):
					raise ValueError( 'filepath contains surrounding whitespace.' )
			self.audio_path = filepath
			if frequency is not None:
				throw_if( 'frequency', frequency )
				if type( frequency ) not in ( int, float ) or frequency != 0:
					raise ValueError( 'frequency must be zero.' )
			if presense is not None:
				throw_if( 'presense', presense )
				if type( presense ) not in ( int, float ) or presense != 0:
					raise ValueError( 'presense must be zero.' )
			self.frequency_penalty = frequency
			self.presence_penalty = presense

			self.model = model
			self.response_format = format
			self.speed = speed
			self.instructions = instruct
			self.input_text = self.normalize_tts_prompt( text=self.text, speed=self.speed,
				instruct=self.instructions )
			
			self.voice = voice if voice is not None else 'Kore'
			
			self.temperature = temperature
			self.top_p = top_p
			self.max_tokens = max_tokens
			self.generation_config = self.build_generation_config( voice=self.voice,
				temperature=self.temperature, top_p=self.top_p, max_tokens=self.max_tokens )
			
			throw_if( 'api_key', self.api_key )
			if self.api_key != self.api_key.strip( ):
				raise ValueError( 'api_key contains surrounding whitespace.' )
			
			self.client = genai.Client( vertexai=False, api_key=self.api_key, http_options=self.http_options )
			
			self.interaction = self.client.interactions.create( model=self.model,
				input=self.input_text, response_format={ 'type': 'audio', },
				generation_config=self.generation_config, store=False )
			
			self.response = self.interaction
			self.content_response = self.interaction
			output_audio = self.interaction.output_audio
			
			if output_audio is None:
				raise ValueError( 'No audio output was returned by Gemini TTS.' )
			
			encoded_audio = output_audio.data
			
			if not encoded_audio:
				raise ValueError( 'Gemini TTS returned an empty audio payload.' )
			
			self.pcm_bytes = None
			self.audio_bytes = base64.b64decode( encoded_audio, validate=True )
			if self.audio_bytes.startswith( b'RIFF' ) and self.audio_bytes[ 8:12 ] == b'WAVE':
				with wave.open( io.BytesIO( self.audio_bytes ), 'rb' ) as audio:
					if not audio.getnframes( ):
						raise ValueError( 'Empty WAV response.' )
			elif (output_audio.mime_type or '').lower( ).split( ';' )[ 0 ] == 'audio/l16':
				self.pcm_bytes = self.audio_bytes
				self.audio_bytes = self.to_wave_bytes( pcm_data=self.pcm_bytes )
			else:
				raise ValueError( 'Expected WAV or linear PCM audio.' )
			
			if self.audio_path is not None:
				with open( self.audio_path, 'wb' ) as audio_file:
					audio_file.write( self.audio_bytes )
				
				return self.audio_path
			
			return self.audio_bytes
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'TTS'
			exception.method = "create_speech( self, text: str, filepath: Optional[ str ]=None, model: str='gemini-3.8-flash-tts', format: str='audio/wav', speed: Optional[ float ]=None, voice: Optional[ str ]=None, frequency: Optional[ float ]=None, presense: Optional[ float ]=None, max_tokens: Optional[ int ]=None, instruct: Optional[ str ]=None, temperature: Optional[ float ]=None, top_p: Optional[ float ]=None ) -> Union[ bytes, str ]"
			Logger( ).write( exception )
			raise exception

class Transcription( Gemini ):
	"""Gemini audio-transcription wrapper.

	Purpose:
		Transcribes local audio files into text through the Gemini Interactions API. The class
		normalizes audio MIME types, builds transcription instructions with optional language
		and time-range constraints, uploads the local audio through the Gemini Files API, and
		submits the uploaded audio as multimodal Interactions input.

	Attributes:
		client (Optional[genai.Client]): Active Gemini SDK client.
		http_options (HttpOptions): Gemini client HTTP configuration.
		transcript (Optional[str]): Text returned by the transcription request.
		file_path (Optional[str]): Local audio-file path.
		mime_type (Optional[str]): Normalized audio MIME type.
		uploaded_file (Optional[File]): File resource uploaded to Gemini.
		interaction (Optional[interactions.Interaction]): Most recent Gemini Interaction.
		response (Optional[interactions.Interaction]): Raw Interaction consumed by application token accounting.
		generation_config (Dict[str, Any]): Interactions generation configuration.
		end_time (float): Audio end in seconds.
		file_uri (Optional[str]): URI of the active audio upload.
		language (Optional[str]): Requested transcription language.
		request (Dict[str, Any]): Prepared Interactions request.
		start_time (float): Audio start in seconds.
		uploaded_mime_type (Optional[str]): MIME type used in the audio request.
	"""
	
	client: Optional[ genai.Client ]
	http_options: HttpOptions
	transcript: Optional[ str ]
	file_path: Optional[ str ]
	mime_type: Optional[ str ]
	uploaded_file: Optional[ File ]
	interaction: Optional[ interactions.Interaction ]
	response: Optional[ interactions.Interaction ]
	generation_config: Dict[ str, Any ]
	end_time: float
	file_uri: Optional[ str ]
	language: Optional[ str ]
	request: Dict[ str, Any ]
	start_time: float
	uploaded_mime_type: Optional[ str ]
	
	def __init__( self, n: int=1, model: str='gemini-3.6-flash', temperature: float=0.8, top_p: float=0.9, frequency: float=0.0, presence: float=0.0, max_tokens: int=10000, instruct: Optional[ str ]=None ) -> None:
		"""Initialize the Transcription wrapper.

		Purpose:
			Initializes transcription settings, local file state, request configuration, and
			response placeholders. The constructor performs local state assignment only and does
			not create a provider client or submit a request.

		Args:
			n (int): Candidate-count value retained for interface compatibility. Defaults to ``1``.
			model (str): Default Gemini audio-understanding model. Defaults to ``'gemini-3.6-flash'``.
			temperature (float): Sampling temperature from 0 to 2. Defaults to ``0.8``.
			top_p (float): Top-p sampling value from 0 to 1. Defaults to ``0.9``.
			frequency (float): Frequency penalty retained for interface compatibility. Defaults to ``0.0``.
			presence (float): Presence penalty retained for interface compatibility. Defaults to ``0.0``.
			max_tokens (int): Nonnegative output-token limit. Zero omits the limit. Defaults to ``10000``.
			instruct (Optional[str]): Optional system instruction text. Defaults to ``None``.

		Returns:
			None: This method initializes object state through side effects.
		"""
		super( ).__init__( )
		self.number = n
		self.model = model
		self.temperature = temperature
		self.top_p = top_p
		self.frequency_penalty = frequency
		self.presence_penalty = presence
		self.max_tokens = max_tokens
		self.instructions = instruct
		self.api_version = 'v1beta'
		self.http_options = types.HttpOptions( api_version=self.api_version )
		self.client = None
		self.transcript = None
		self.file_path = None
		self.mime_type = None
		self.uploaded_file = None
		self.interaction = None
		self.response = None
		self.content_response = None
		self.generation_config = { }
		self.end_time = 0.0
		self.file_uri = None
		self.language = None
		self.request = { }
		self.start_time = 0.0
		self.uploaded_mime_type = None
	
	@property
	def model_options( self ) -> List[ str ]:
		"""Return supported audio-transcription models.

		Purpose:
			Provides the Gemini audio-understanding model identifiers exposed by the Jeni Audio
			mode.

		Returns:
			List[str]: Supported Gemini transcription-model identifiers.
		"""
		return [ 'gemini-3.6-flash', 'gemini-3.1-pro-preview', 'gemini-3.5-flash-lite', 'gemini-3.8-flash' ]
	
	@property
	def language_options( self ) -> List[ str ]:
		"""Return supported transcription language hints.

		Purpose:
			Provides optional spoken-language hints consumed by the Jeni Audio controls.

		Returns:
			List[str]: Supported language-hint values.
		"""
		return [ '', 'Auto Detect', 'English', 'Spanish', 'French', 'German', 'Italian',
			'Portuguese', 'Dutch', 'Russian', 'Ukrainian', 'Polish', 'Arabic', 'Hebrew', 'Hindi',
			'Bengali', 'Urdu', 'Chinese', 'Japanese', 'Korean', 'Vietnamese', 'Thai', 'Indonesian',
			'Filipino', ]
	
	@property
	def mime_options( self ) -> List[ str ]:
		"""Return supported audio MIME types.

		Purpose:
			Provides audio MIME-type values accepted by the Jeni Audio mode.

		Returns:
			List[str]: Supported audio MIME types.
		"""
		return [ 'audio/wav', 'audio/mpeg', 'audio/mp3', 'audio/mp4', 'audio/x-m4a', 'audio/aac',
			'audio/ogg', 'audio/flac', 'audio/webm', ]
	
	def normalize_mime_type( self, path: str, mime_type: Optional[ str ]=None ) -> str:
		"""Normalize an audio MIME type.

		Purpose:
			Uses an explicitly supplied MIME type when available and otherwise derives the MIME
			type from the local file extension.

		Args:
			path (str): Local audio-file path.
			mime_type (Optional[str]): Optional explicit audio MIME type. Defaults to ``None``.

		Returns:
			str: Normalized audio MIME type.

		Raises:
			Error: Raised when validation or MIME-type normalization fails.
		"""
		try:
			throw_if( 'path', path )
			if path != path.strip( ):
				raise ValueError( 'path contains surrounding whitespace.' )
			file_suffix = Path( path ).suffix.lower( )
			mime_types = { '.wav': 'audio/wav', '.mp3': 'audio/mpeg', '.mpeg': 'audio/mpeg',
				'.mp4': 'audio/mp4', '.m4a': 'audio/mp4', '.aac': 'audio/aac', '.ogg': 'audio/ogg',
				'.oga': 'audio/ogg', '.flac': 'audio/flac', '.webm': 'audio/webm' }
			if mime_type is None or mime_type == '':
				mime_type = mime_types.get( file_suffix )
			if mime_type not in self.mime_options:
				raise ValueError( 'Unsupported audio MIME type.' )
			self.file_path = path
			self.mime_type = mime_type
			return self.mime_type
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Transcription'
			exception.method = 'normalize_mime_type( self, path: str, mime_type: Optional[ str ]=None ) -> str'
			Logger( ).write( exception )
			raise exception
	
	def build_prompt( self, language: Optional[ str ]=None, start_time: float=0.0, end_time: float=0.0 ) -> str:
		"""Build the transcription prompt.

		Purpose:
			Constructs the transcription instruction and adds optional spoken-language and
			time-range constraints without altering the source audio.

		Args:
			language (Optional[str]): Optional spoken-language hint. Defaults to ``None``.
			start_time (float): Optional starting timestamp in seconds. Defaults to ``0.0``.
			end_time (float): Optional ending timestamp in seconds. Defaults to ``0.0``.

		Returns:
			str: Complete transcription prompt.

		Raises:
			Error: Raised when prompt construction fails.
		"""
		try:
			throw_if( 'start_time', start_time )
			if isinstance( start_time, bool ) or (isinstance( start_time, float ) and not math.isfinite( start_time )):
				raise ValueError( 'start_time must be a finite number.' )
			if start_time < 0:
				raise ValueError( 'start_time must be at least 0.' )
			throw_if( 'end_time', end_time )
			if isinstance( end_time, bool ) or (isinstance( end_time, float ) and not math.isfinite( end_time )):
				raise ValueError( 'end_time must be a finite number.' )
			if end_time < 0:
				raise ValueError( 'end_time must be at least 0.' )
			if end_time and end_time <= start_time:
				raise ValueError( 'Audio end time must follow start time.' )
			if language is not None and not isinstance( language, str ):
				raise TypeError( 'Expected a language string.' )
			self.language = language
			self.start_time = start_time
			self.end_time = end_time
			prompt_parts: List[ str ] = [
				'Transcribe the spoken content in this audio accurately.',
				'Return only the transcript unless the supplied instructions require '
				'additional formatting.', ]
			
			language_name = ( self.language or '' ).strip( )
			
			if language_name and language_name.lower( ) != 'auto detect':
				prompt_parts.append( f'The expected spoken language is '
				                          f'{language_name}.' )
			
			if self.start_time > 0.0 and self.end_time > self.start_time:
				prompt_parts.append(
					f'Transcribe only the segment from {self.start_time:.3f} seconds '
					f'through {self.end_time:.3f} seconds.' )
			
			elif self.start_time > 0.0:
				prompt_parts.append( f'Begin transcription at {self.start_time:.3f} '
				                          f'seconds.' )
			
			elif self.end_time > 0.0:
				prompt_parts.append( f'Stop transcription at {self.end_time:.3f} seconds.' )
			
			self.prompt = '\n'.join( prompt_parts )
			return self.prompt
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Transcription'
			exception.method = 'build_prompt( self, language: Optional[ str ]=None, start_time: float=0.0, end_time: float=0.0 ) -> str'
			Logger( ).write( exception )
			raise exception
	
	def build_generation_config( self, temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, max_tokens: int=0 ) -> Dict[ str, Any ]:
		"""Build the transcription generation configuration.

		Purpose:
			Converts supported Jeni inference controls into the Interactions generation
			configuration.

		Args:
			temperature (Optional[float]): Sampling temperature from 0 to 2. Defaults to ``None``.
			top_p (Optional[float]): Top-p sampling value from 0 to 1. Defaults to ``None``.
			max_tokens (int): Nonnegative output-token limit. Zero omits the limit. Defaults to ``0``.

		Returns:
			Dict[str, Any]: Interactions generation configuration.

		Raises:
			Error: Raised when configuration construction fails.
		"""
		try:
			if temperature is not None and ( type( temperature ) not in ( int, float ) or not 0 <= temperature <= 2 ):
				raise ValueError( 'Temperature must be between 0 and 2.' )
			if top_p is not None and ( type( top_p ) not in ( int, float ) or not 0 <= top_p <= 1 ):
				raise ValueError( 'Top P must be between 0 and 1.' )
			if max_tokens is not None and ( type( max_tokens ) is not int or max_tokens < 0 ):
				raise ValueError( 'Expected a nonnegative integer token limit.' )
			self.temperature = temperature
			self.top_p = top_p
			self.max_tokens = max_tokens
			self.generation_config = self.sampling_config( )
			return self.generation_config
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Transcription'
			exception.method = 'build_generation_config( self, temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, max_tokens: int=0 ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception
	
	def transcribe( self, path: str, model: str='gemini-3.6-flash', language: Optional[ str ]=None, mime_type: Optional[ str ]=None, temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, frequency: Optional[ float ]=None, presence: Optional[ float ]=None, max_tokens: Optional[ int ]=None, start_time: float=0.0, end_time: float=0.0, instruct: Optional[ str ]=None ) -> str:
		"""Transcribe audio through the Gemini Interactions API.

		Purpose:
			Uploads the local audio file, constructs a multimodal Interactions request using the
			uploaded file URI and MIME type, and returns the generated transcript.

		Args:
			path (str): Local audio-file path.
			model (str): Gemini audio-understanding model. Defaults to ``'gemini-3.6-flash'``.
			language (Optional[str]): Optional spoken-language hint. Defaults to ``None``.
			mime_type (Optional[str]): Optional explicit audio MIME type. Defaults to ``None``.
			temperature (Optional[float]): Sampling temperature from 0 to 2. Defaults to ``None``.
			top_p (Optional[float]): Top-p sampling value from 0 to 1. Defaults to ``None``.
			frequency (Optional[float]): Frequency penalty retained for UI compatibility. Defaults to ``None``.
			presence (Optional[float]): Presence penalty retained for UI compatibility. Defaults to ``None``.
			max_tokens (Optional[int]): Nonnegative output-token limit. Zero omits the limit. Defaults to ``None``.
			start_time (float): Optional starting timestamp in seconds. Defaults to ``0.0``.
			end_time (float): Optional ending timestamp in seconds. Defaults to ``0.0``.
			instruct (Optional[str]): Optional system instruction text. Defaults to ``None``.

		Returns:
			str: Generated transcript.

		Raises:
			Error: Raised when validation, upload, request execution, or response extraction
				fails.
		"""
		try:
			throw_if( 'path', path )
			if path != path.strip( ):
				raise ValueError( 'path contains surrounding whitespace.' )
			throw_if( 'model', model )
			if model != model.strip( ):
				raise ValueError( 'model contains surrounding whitespace.' )
			throw_if( 'start_time', start_time )
			throw_if( 'end_time', end_time )
			if any( type( time_value ) not in ( int, float ) or not math.isfinite( time_value ) for time_value in ( start_time, end_time ) ):
				raise ValueError( 'Expected finite audio timestamps.' )
			if start_time < 0 or end_time < 0 or ( end_time and end_time <= start_time ):
				raise ValueError( 'Invalid audio interval.' )
			if language is not None and not isinstance( language, str ):
				raise TypeError( 'Expected a language string.' )
			if temperature is not None and ( type( temperature ) not in ( int, float ) or not 0 <= temperature <= 2 ):
				raise ValueError( 'Temperature must be between 0 and 2.' )
			if top_p is not None and ( type( top_p ) not in ( int, float ) or not 0 <= top_p <= 1 ):
				raise ValueError( 'Top P must be between 0 and 1.' )
			if max_tokens is not None and ( type( max_tokens ) is not int or max_tokens < 0 ):
				raise ValueError( 'Expected a nonnegative token limit.' )
			self.file_path = path
			if model not in self.model_options:
				raise ValueError( 'Unsupported model.' )
			self.model = model
			if frequency is not None:
				throw_if( 'frequency', frequency )
				if type( frequency ) not in ( int, float ) or frequency != 0:
					raise ValueError( 'frequency must be zero.' )
			if presence is not None:
				throw_if( 'presence', presence )
				if type( presence ) not in ( int, float ) or presence != 0:
					raise ValueError( 'presence must be zero.' )
			self.frequency_penalty = (
				frequency if frequency is not None else self.frequency_penalty)
			self.presence_penalty = (presence if presence is not None else self.presence_penalty)
			self.instructions = (instruct if instruct is not None else self.instructions)
			self.mime_type = self.normalize_mime_type( path=self.file_path,
				mime_type=mime_type )
			self.start_time = start_time
			self.end_time = end_time
			self.language = language
			self.prompt = self.build_prompt( language=self.language, start_time=self.start_time,
				end_time=self.end_time )
			self.temperature = temperature if temperature is not None else self.temperature
			self.top_p = top_p if top_p is not None else self.top_p
			self.max_tokens = max_tokens if max_tokens is not None else self.max_tokens
			self.generation_config = self.build_generation_config( temperature=self.temperature,
				top_p=self.top_p, max_tokens=self.max_tokens )
			throw_if( 'api_key', self.api_key )
			if self.api_key != self.api_key.strip( ):
				raise ValueError( 'api_key contains surrounding whitespace.' )
			
			execute_audio_interaction( self )
			self.transcript = ( self.interaction.output_text or '' ).strip( )

			if not self.transcript:
				raise ValueError( 'Gemini returned an empty transcription.' )

			return self.transcript
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Transcription'
			exception.method = "transcribe( self, path: str, model: str='gemini-3.6-flash', language: Optional[ str ]=None, mime_type: Optional[ str ]=None, temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, frequency: Optional[ float ]=None, presence: Optional[ float ]=None, max_tokens: Optional[ int ]=None, start_time: float=0.0, end_time: float=0.0, instruct: Optional[ str ]=None ) -> str"
			Logger( ).write( exception )
			raise exception

class Translation( Gemini ):
	"""Gemini audio-translation wrapper.

	Purpose:
		Translates spoken audio into target-language text through the Gemini Interactions API.
		The class normalizes audio MIME types, builds translation instructions with source and
		target language hints, uploads the local audio through the Gemini Files API, and submits
		the uploaded audio as multimodal Interactions input.

	Attributes:
		client (Optional[genai.Client]): Active Gemini SDK client.
		http_options (HttpOptions): Gemini client HTTP configuration.
		target_language (Optional[str]): Requested translation target language.
		source_language (Optional[str]): Optional spoken source-language hint.
		file_path (Optional[str]): Local audio-file path.
		mime_type (Optional[str]): Normalized audio MIME type.
		translation (Optional[str]): Text returned by the translation request.
		uploaded_file (Optional[File]): File resource uploaded to Gemini.
		interaction (Optional[interactions.Interaction]): Most recent Gemini Interaction.
		response (Optional[interactions.Interaction]): Raw Interaction consumed by application token accounting.
		generation_config (Dict[str, Any]): Interactions generation configuration.
		end_time (float): Audio end in seconds.
		file_uri (Optional[str]): URI of the active audio upload.
		request (Dict[str, Any]): Prepared Interactions request.
		start_time (float): Audio start in seconds.
		uploaded_mime_type (Optional[str]): MIME type used in the audio request.
	"""
	
	client: Optional[ genai.Client ]
	http_options: HttpOptions
	target_language: Optional[ str ]
	source_language: Optional[ str ]
	file_path: Optional[ str ]
	mime_type: Optional[ str ]
	translation: Optional[ str ]
	uploaded_file: Optional[ File ]
	interaction: Optional[ interactions.Interaction ]
	response: Optional[ interactions.Interaction ]
	generation_config: Dict[ str, Any ]
	end_time: float
	file_uri: Optional[ str ]
	request: Dict[ str, Any ]
	start_time: float
	uploaded_mime_type: Optional[ str ]
	
	def __init__( self, n: int=1, model: str='gemini-3.6-flash', temperature: float=0.8, top_p: float=0.9, frequency: float=0.0, presence: float=0.0, max_tokens: int=10000, instruct: Optional[ str ]=None ) -> None:
		"""Initialize the Translation wrapper.

		Purpose:
			Initializes translation settings, language state, local file state, request
			configuration, and response placeholders. The constructor performs local state
			assignment only.

		Args:
			n (int): Candidate-count value retained for interface compatibility. Defaults to ``1``.
			model (str): Default Gemini audio-understanding model. Defaults to ``'gemini-3.6-flash'``.
			temperature (float): Sampling temperature from 0 to 2. Defaults to ``0.8``.
			top_p (float): Top-p sampling value from 0 to 1. Defaults to ``0.9``.
			frequency (float): Frequency penalty retained for interface compatibility. Defaults to ``0.0``.
			presence (float): Presence penalty retained for interface compatibility. Defaults to ``0.0``.
			max_tokens (int): Nonnegative output-token limit. Zero omits the limit. Defaults to ``10000``.
			instruct (Optional[str]): Optional system instruction text. Defaults to ``None``.

		Returns:
			None: This method initializes object state through side effects.
		"""
		super( ).__init__( )
		self.number = n
		self.model = model
		self.temperature = temperature
		self.top_p = top_p
		self.frequency_penalty = frequency
		self.presence_penalty = presence
		self.max_tokens = max_tokens
		self.instructions = instruct
		self.api_version = 'v1beta'
		self.http_options = types.HttpOptions( api_version=self.api_version )
		self.client = None
		self.target_language = None
		self.source_language = None
		self.file_path = None
		self.mime_type = None
		self.translation = None
		self.uploaded_file = None
		self.interaction = None
		self.response = None
		self.content_response = None
		self.generation_config = { }
		self.end_time = 0.0
		self.file_uri = None
		self.request = { }
		self.start_time = 0.0
		self.uploaded_mime_type = None
	
	@property
	def model_options( self ) -> List[ str ]:
		"""Return supported audio-translation models.

		Purpose:
			Provides the Gemini audio-understanding model identifiers exposed by the Jeni Audio
			mode.

		Returns:
			List[str]: Supported Gemini translation-model identifiers.
		"""
		return [ 'gemini-3.6-flash', 'gemini-3.1-pro-preview', 'gemini-3.5-flash-lite', 'gemini-3.8-flash' ]
	
	@property
	def language_options( self ) -> List[ str ]:
		"""Return supported translation languages.

		Purpose:
			Provides source and target language values consumed by the Jeni Audio controls.

		Returns:
			List[str]: Supported translation language values.
		"""
		return [ 'English', 'Spanish', 'French', 'German', 'Italian', 'Portuguese', 'Dutch',
			'Russian', 'Ukrainian', 'Polish', 'Arabic', 'Hebrew', 'Hindi', 'Bengali', 'Urdu',
			'Chinese', 'Japanese', 'Korean', 'Vietnamese', 'Thai', 'Indonesian', 'Filipino', ]
	
	@property
	def mime_options( self ) -> List[ str ]:
		"""Return supported audio MIME types.

		Purpose:
			Provides audio MIME-type values accepted by the Jeni Audio mode.

		Returns:
			List[str]: Supported audio MIME types.
		"""
		return [ 'audio/wav', 'audio/mpeg', 'audio/mp3', 'audio/mp4', 'audio/x-m4a', 'audio/aac',
			'audio/ogg', 'audio/flac', 'audio/webm', ]

	def normalize_mime_type( self, path: str, mime_type: Optional[ str ]=None ) -> str:
		"""Normalize an audio MIME type.

		Purpose:
			Uses an explicitly supplied MIME type when available and otherwise derives the MIME
			type from the local file extension.

		Args:
			path (str): Local audio-file path.
			mime_type (Optional[str]): Optional explicit audio MIME type. Defaults to ``None``.

		Returns:
			str: Normalized audio MIME type.

		Raises:
			Error: Raised when validation or MIME-type normalization fails.
		"""
		try:
			throw_if( 'path', path )
			if path != path.strip( ):
				raise ValueError( 'path contains surrounding whitespace.' )
			file_suffix = Path( path ).suffix.lower( )
			mime_types = { '.wav': 'audio/wav', '.mp3': 'audio/mpeg', '.mpeg': 'audio/mpeg',
				'.mp4': 'audio/mp4', '.m4a': 'audio/mp4', '.aac': 'audio/aac', '.ogg': 'audio/ogg',
				'.oga': 'audio/ogg', '.flac': 'audio/flac', '.webm': 'audio/webm' }
			if mime_type is None or mime_type == '':
				mime_type = mime_types.get( file_suffix )
			if mime_type not in self.mime_options:
				raise ValueError( 'Unsupported audio MIME type.' )
			self.file_path = path
			self.mime_type = mime_type
			return self.mime_type
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Translation'
			exception.method = 'normalize_mime_type( self, path: str, mime_type: Optional[ str ]=None ) -> str'
			Logger( ).write( exception )
			raise exception
	
	def build_prompt( self, target_language: str, source_language: Optional[ str ]=None, start_time: float=0.0, end_time: float=0.0 ) -> str:
		"""Build the audio-translation prompt.

		Purpose:
			Constructs a target-language translation instruction and adds optional source-language
			and time-range constraints.

		Args:
			target_language (str): Requested translation target language.
			source_language (Optional[str]): Optional spoken source-language hint. Defaults to ``None``.
			start_time (float): Optional starting timestamp in seconds. Defaults to ``0.0``.
			end_time (float): Optional ending timestamp in seconds. Defaults to ``0.0``.

		Returns:
			str: Complete translation prompt.

		Raises:
			Error: Raised when validation or prompt construction fails.
		"""
		try:
			throw_if( 'target_language', target_language )
			if target_language != target_language.strip( ):
				raise ValueError( 'target_language contains surrounding whitespace.' )
			throw_if( 'start_time', start_time )
			if isinstance( start_time, bool ) or (isinstance( start_time, float ) and not math.isfinite( start_time )):
				raise ValueError( 'start_time must be a finite number.' )
			if start_time < 0:
				raise ValueError( 'start_time must be at least 0.' )
			throw_if( 'end_time', end_time )
			if isinstance( end_time, bool ) or (isinstance( end_time, float ) and not math.isfinite( end_time )):
				raise ValueError( 'end_time must be a finite number.' )
			if end_time < 0:
				raise ValueError( 'end_time must be at least 0.' )
			if end_time and end_time <= start_time:
				raise ValueError( 'Audio end time must follow start time.' )
			if source_language is not None and not isinstance( source_language, str ):
				raise TypeError( 'Expected a source language string.' )
			self.target_language = target_language
			self.source_language = source_language
			self.start_time = start_time
			self.end_time = end_time
			prompt_parts: List[ str ] = [ f'Translate all spoken content in this audio into '
			                                   f'{self.target_language}.',
				'Return only the translated text unless the supplied instructions require '
				'additional formatting.',
				'Preserve the original meaning, tone, names, numbers, and technical '
				'terminology.', ]
			
			source_language_name = ( self.source_language or '' ).strip( )
			if source_language_name and source_language_name.lower( ) != 'auto detect':
				prompt_parts.append( f'The expected source language is '
				                          f'{source_language_name}.' )
			
			if self.start_time > 0.0 and self.end_time > self.start_time:
				prompt_parts.append(
					f'Translate only the segment from {self.start_time:.3f} seconds '
					f'through {self.end_time:.3f} seconds.' )
			
			elif self.start_time > 0.0:
				prompt_parts.append( f'Begin translation at {self.start_time:.3f} seconds.' )
			
			elif self.end_time > 0.0:
				prompt_parts.append( f'Stop translation at {self.end_time:.3f} seconds.' )
			
			self.prompt = '\n'.join( prompt_parts )
			return self.prompt
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Translation'
			exception.method = 'build_prompt( self, target_language: str, source_language: Optional[ str ]=None, start_time: float=0.0, end_time: float=0.0 ) -> str'
			Logger( ).write( exception )
			raise exception
	
	def build_generation_config( self, temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, max_tokens: int=0 ) -> Dict[ str, Any ]:
		"""Build the translation generation configuration.

		Purpose:
			Converts supported Jeni inference controls into the Interactions generation
			configuration.

		Args:
			temperature (Optional[float]): Sampling temperature from 0 to 2. Defaults to ``None``.
			top_p (Optional[float]): Top-p sampling value from 0 to 1. Defaults to ``None``.
			max_tokens (int): Nonnegative output-token limit. Zero omits the limit. Defaults to ``0``.

		Returns:
			Dict[str, Any]: Interactions generation configuration.

		Raises:
			Error: Raised when configuration construction fails.
		"""
		try:
			if temperature is not None and ( type( temperature ) not in ( int, float ) or not 0 <= temperature <= 2 ):
				raise ValueError( 'Temperature must be between 0 and 2.' )
			if top_p is not None and ( type( top_p ) not in ( int, float ) or not 0 <= top_p <= 1 ):
				raise ValueError( 'Top P must be between 0 and 1.' )
			if max_tokens is not None and ( type( max_tokens ) is not int or max_tokens < 0 ):
				raise ValueError( 'Expected a nonnegative integer token limit.' )
			self.temperature = temperature
			self.top_p = top_p
			self.max_tokens = max_tokens
			self.generation_config = self.sampling_config( )
			return self.generation_config
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Translation'
			exception.method = 'build_generation_config( self, temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, max_tokens: int=0 ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception
	
	def translate( self, path: str, target_language: str, model: str='gemini-3.6-flash', source_language: Optional[ str ]=None, mime_type: Optional[ str ]=None, temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, frequency: Optional[ float ]=None, presence: Optional[ float ]=None, max_tokens: Optional[ int ]=None, start_time: float=0.0, end_time: float=0.0, instruct: Optional[ str ]=None ) -> str:
		"""Translate audio through the Gemini Interactions API.

		Purpose:
			Uploads the local audio file, constructs a multimodal Interactions request using the
			uploaded file URI and MIME type, and returns the generated target-language text.

		Args:
			path (str): Local audio-file path.
			target_language (str): Requested translation target language.
			model (str): Gemini audio-understanding model. Defaults to ``'gemini-3.6-flash'``.
			source_language (Optional[str]): Optional spoken source-language hint. Defaults to ``None``.
			mime_type (Optional[str]): Optional explicit audio MIME type. Defaults to ``None``.
			temperature (Optional[float]): Sampling temperature from 0 to 2. Defaults to ``None``.
			top_p (Optional[float]): Top-p sampling value from 0 to 1. Defaults to ``None``.
			frequency (Optional[float]): Frequency penalty retained for UI compatibility. Defaults to ``None``.
			presence (Optional[float]): Presence penalty retained for UI compatibility. Defaults to ``None``.
			max_tokens (Optional[int]): Nonnegative output-token limit. Zero omits the limit. Defaults to ``None``.
			start_time (float): Optional starting timestamp in seconds. Defaults to ``0.0``.
			end_time (float): Optional ending timestamp in seconds. Defaults to ``0.0``.
			instruct (Optional[str]): Optional system instruction text. Defaults to ``None``.

		Returns:
			str: Generated target-language translation.

		Raises:
			Error: Raised when validation, upload, request execution, or response extraction
				fails.
		"""
		try:
			throw_if( 'path', path )
			if path != path.strip( ):
				raise ValueError( 'path contains surrounding whitespace.' )
			throw_if( 'target_language', target_language )
			if target_language != target_language.strip( ):
				raise ValueError( 'target_language contains surrounding whitespace.' )
			throw_if( 'model', model )
			if model != model.strip( ):
				raise ValueError( 'model contains surrounding whitespace.' )
			throw_if( 'start_time', start_time )
			throw_if( 'end_time', end_time )
			if any( type( time_value ) not in ( int, float ) or not math.isfinite( time_value ) for time_value in ( start_time, end_time ) ):
				raise ValueError( 'Expected finite audio timestamps.' )
			if start_time < 0 or end_time < 0 or ( end_time and end_time <= start_time ):
				raise ValueError( 'Invalid audio interval.' )
			if source_language is not None and not isinstance( source_language, str ):
				raise TypeError( 'Expected a language string.' )
			if temperature is not None and ( type( temperature ) not in ( int, float ) or not 0 <= temperature <= 2 ):
				raise ValueError( 'Temperature must be between 0 and 2.' )
			if top_p is not None and ( type( top_p ) not in ( int, float ) or not 0 <= top_p <= 1 ):
				raise ValueError( 'Top P must be between 0 and 1.' )
			if max_tokens is not None and ( type( max_tokens ) is not int or max_tokens < 0 ):
				raise ValueError( 'Expected a nonnegative token limit.' )
			self.file_path = path
			self.target_language = target_language
			if model not in self.model_options:
				raise ValueError( 'Unsupported model.' )
			self.model = model
			if frequency is not None:
				throw_if( 'frequency', frequency )
				if type( frequency ) not in ( int, float ) or frequency != 0:
					raise ValueError( 'frequency must be zero.' )
			if presence is not None:
				throw_if( 'presence', presence )
				if type( presence ) not in ( int, float ) or presence != 0:
					raise ValueError( 'presence must be zero.' )
			self.frequency_penalty = (
				frequency if frequency is not None else self.frequency_penalty)
			self.presence_penalty = (presence if presence is not None else self.presence_penalty)
			self.instructions = (instruct if instruct is not None else self.instructions)
			self.mime_type = self.normalize_mime_type( path=self.file_path,
				mime_type=mime_type )
			self.start_time = start_time
			self.end_time = end_time
			self.source_language = source_language
			self.prompt = self.build_prompt( target_language=self.target_language,
				source_language=self.source_language, start_time=self.start_time,
				end_time=self.end_time )
			self.temperature = temperature if temperature is not None else self.temperature
			self.top_p = top_p if top_p is not None else self.top_p
			self.max_tokens = max_tokens if max_tokens is not None else self.max_tokens
			self.generation_config = self.build_generation_config( temperature=self.temperature,
				top_p=self.top_p, max_tokens=self.max_tokens )
			throw_if( 'api_key', self.api_key )
			if self.api_key != self.api_key.strip( ):
				raise ValueError( 'api_key contains surrounding whitespace.' )
			execute_audio_interaction( self )
			self.translation = ( self.interaction.output_text or '' ).strip( )
			if not self.translation:
				raise ValueError( 'Gemini returned an empty audio translation.' )

			return self.translation
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Translation'
			exception.method = "translate( self, path: str, target_language: str, model: str='gemini-3.6-flash', source_language: Optional[ str ]=None, mime_type: Optional[ str ]=None, temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, frequency: Optional[ float ]=None, presence: Optional[ float ]=None, max_tokens: Optional[ int ]=None, start_time: float=0.0, end_time: float=0.0, instruct: Optional[ str ]=None ) -> str"
			Logger( ).write( exception )
			raise exception

class Files( Gemini ):
	"""Gemini file and document workflow wrapper.

	Purpose:
		Manages Gemini Files API resources and executes document, web-search, and Google Maps
		model workflows. File lifecycle operations remain on the specialized Files API, while
		document reasoning and grounded generation use the Gemini Interactions API.

	Attributes:
		client (Optional[genai.Client]): Active Google Gen AI client.
		storage_client (Optional[storage.Client]): Google Cloud Storage client.
		project_id (Optional[str]): Google Cloud project identifier.
		project_location (Optional[str]): Google Cloud location.
		file_id (Optional[str]): Active Gemini file resource name.
		bucket_id (Optional[str]): Active Google Cloud Storage bucket name.
		display_name (Optional[str]): Uploaded file display name.
		mime_type (Optional[str]): Active file MIME type.
		file_path (Optional[str]): Active local file path.
		file_list (List[str]): Google Cloud Storage object names returned by the latest list operation.
		file_paths (List[str]): Local paths used by a multi-document request.
		file_lists (List[File]): Uploaded Gemini file resources used by a multi-document request.
		response (Optional[Any]): Most recent Files API or Interactions response.
		interaction (Optional[interactions.Interaction]): Most recent Gemini Interaction.
		use_vertex (bool): Compatibility flag retained for application configuration.
		collections (Dict[str, str]): Compatibility collection mapping.
		documents (Dict[str, str]): Compatibility document mapping.
		bucket (Optional[storage.Bucket]): Selected Cloud Storage bucket.
		contents (Optional[List[Dict[str, Any]]]): Document input blocks.
		files (List[str]): Names returned by the last file listing.
		generation_config (Dict[str, Any]): Validated generation settings.
		grounding_sources (List[Dict[str, Any]]): Grounding records in response order.
		http_options (HttpOptions): Client API version settings.
		media_resolution (Optional[str]): Selected media resolution.
		output_text (str): Latest generated text.
		prefix (Optional[str]): Prefix for listing stored objects.
		request (Dict[str, Any]): Prepared Interactions request.
		tool_type (Optional[str]): Selected grounding tool.
		upload_config (Optional[types.UploadFileConfig]): Display settings for uploads.
	"""

	client: Optional[ genai.Client ]
	storage_client: Optional[ storage.Client ]
	project_id: Optional[ str ]
	project_location: Optional[ str ]
	file_id: Optional[ str ]
	bucket_id: Optional[ str ]
	display_name: Optional[ str ]
	mime_type: Optional[ str ]
	file_path: Optional[ str ]
	file_list: List[ str ]
	file_paths: List[ str ]
	file_lists: List[ File ]
	response: Optional[ Any ]
	interaction: Optional[ interactions.Interaction ]
	use_vertex: bool
	collections: Dict[ str, str ]
	documents: Dict[ str, str ]
	bucket: Optional[ storage.Bucket ]
	contents: Optional[ List[ Dict[ str, Any ] ] ]
	files: List[ str ]
	generation_config: Dict[ str, Any ]
	grounding_sources: List[ Dict[ str, Any ] ]
	http_options: HttpOptions
	media_resolution: Optional[ str ]
	output_text: str
	prefix: Optional[ str ]
	request: Dict[ str, Any ]
	tool_type: Optional[ str ]
	upload_config: Optional[ types.UploadFileConfig ]

	def __init__( self, model: str='gemini-3.6-flash' ) -> None:
		"""Initialize the Files wrapper.

		Purpose:
			Initializes file lifecycle, document request, storage, and response state. The
			constructor performs local assignment only.

		Args:
			model (str): Default Gemini model used for document workflows. Defaults to ``'gemini-3.6-flash'``.

		Returns:
			None: This method initializes object state through side effects.
		"""
		super( ).__init__( )
		self.project_id = cfg.SESSION_PROJECT.get( ) or cfg.GOOGLE_CLOUD_PROJECT_ID
		self.project_location = cfg.GOOGLE_CLOUD_LOCATION
		self.model = model
		self.api_version = 'v1beta'
		self.http_options = types.HttpOptions( api_version=self.api_version )
		self.client = None
		self.storage_client = None
		self.bucket_id = None
		self.file_id = None
		self.display_name = None
		self.mime_type = None
		self.file_path = None
		self.file_list = [ ]
		self.file_paths = [ ]
		self.file_lists = [ ]
		self.files = [ ]
		self.response = None
		self.interaction = None
		self.use_vertex = False
		self.collections = { }
		self.documents = { }
		self.contents = None
		self.generation_config = { }
		self.tool_config = [ ]
		self.grounding_sources = [ ]
		self.bucket = None
		self.media_resolution = None
		self.output_text = ''
		self.prefix = None
		self.request = { }
		self.tool_type = None
		self.upload_config = None

	@property
	def file_options( self ) -> List[ str ]:
		"""Return cached file resource names.

		Purpose:
			Expose the last successful listing without initiating another network request.

		Returns:
			List[str]: Cached Gemini file resource names.
		"""
		return self.files.copy( )

	@property
	def model_options( self ) -> List[ str ]:
		"""Return supported document models.

		Purpose:
			Restrict model selections to the generation models configured for this workflow.

		Returns:
			List[str]: Supported Gemini model identifiers.
		"""
		return [ 'gemini-3.6-flash', 'gemini-3.5-flash-lite', 'gemini-3.1-pro-preview', 'gemini-3.1-flash-lite', 'gemini-3.8-flash', 'gemini-2.5-flash-lite' ]

	@property
	def include_options( self ) -> List[ str ]:
		"""Return compatibility include options.

		Purpose:
			Preserve the option identifiers consumed by existing controls.

		Returns:
			List[str]: Existing application include-option values.
		"""
		return [ 'file_search_call.results', 'message.input_image.image_url',
			'message.output_text.logprobs', 'reasoning.encrypted_content' ]

	@property
	def reasoning_options( self ) -> List[ str ]:
		"""Return supported thinking levels.

		Purpose:
			Populate the thinking-level selector for document requests.

		Returns:
			List[str]: Supported thinking-level values.
		"""
		return [ 'THINKING_LEVEL_UNSPECIFIED', 'MINIMAL', 'LOW', 'MEDIUM', 'HIGH' ]

	@property
	def choice_options( self ) -> List[ str ]:
		"""Return supported tool-choice values.

		Purpose:
			Expose the tool selection modes used by the interface.

		Returns:
			List[str]: Supported tool-choice values.
		"""
		return [ 'AUTO', 'ANY', 'NONE', 'VALIDATED' ]

	@property
	def tool_options( self ) -> List[ str ]:
		"""Return supported Interactions tools.

		Purpose:
			Supply the available document tools to the interface.

		Returns:
			List[str]: Supported tool identifiers.
		"""
		return [ 'google_search', 'google_maps', 'url_context', 'code_execution' ]

	@property
	def modality_options( self ) -> List[ str ]:
		"""Return supported response modalities.

		Purpose:
			Populate the document response selector.

		Returns:
			List[str]: Supported response modality values.
		"""
		return [ 'TEXT' ]

	@property
	def media_options( self ) -> List[ str ]:
		"""Return supported media-resolution values.

		Purpose:
			Preserve compatibility with saved media-resolution selections.

		Returns:
			List[str]: Supported media-resolution values.
		"""
		return [ 'media_resolution_high', 'media_resolution_medium',
			'media_resolution_low' ]

	def create_client( self ) -> genai.Client:
		"""Create the Google Gen AI client.

		Purpose:
			Create the Developer API client with the credential captured at construction.

		Returns:
			genai.Client: Configured provider client.

		Raises:
			Error: Raised when API-key validation or client creation fails.
		"""
		try:
			throw_if( 'api_key', self.api_key )
			if self.api_key != self.api_key.strip( ):
				raise ValueError( 'api_key contains surrounding whitespace.' )
			self.client = genai.Client( vertexai=False,
				api_key=self.api_key,
				http_options=self.http_options )
			return self.client
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Files'
			exception.method = 'create_client( self ) -> genai.Client'
			Logger( ).write( exception )
			raise exception

	def normalize_mime_type( self, filepath: str ) -> str:
		"""Resolve the MIME type for a local file.

		Purpose:
			Determine how to represent local file content in an interaction.

		Args:
			filepath (str): Local file path.

		Returns:
			str: Resolved MIME type.

		Raises:
			Error: Raised when validation or MIME-type resolution fails.
		"""
		try:

			throw_if( 'filepath', filepath )
			if filepath != filepath.strip( ):
				raise ValueError( 'filepath contains surrounding whitespace.' )
			self.file_path = filepath
			self.mime_type = mimetypes.guess_type( self.file_path )[ 0 ]

			if self.mime_type:
				return self.mime_type

			suffix = Path( self.file_path ).suffix.lower( )
			mime_types = {
				'.pdf': 'application/pdf',
				'.txt': 'text/plain',
				'.md': 'text/markdown',
				'.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
				'.csv': 'text/csv',
				'.json': 'application/json',
				'.png': 'image/png',
				'.jpg': 'image/jpeg',
				'.jpeg': 'image/jpeg',
				'.webp': 'image/webp',
			}
			self.mime_type = mime_types.get( suffix, 'application/octet-stream' )
			return self.mime_type
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Files'
			exception.method = 'normalize_mime_type( self, filepath: str ) -> str'
			Logger( ).write( exception )
			raise exception

	def upload( self, filepath: str, name: Optional[ str ]=None ) -> File:
		"""Upload a local file through the Gemini Files API.

		Purpose:
			Send a local file and return its provider resource for later use.

		Args:
			filepath (str): Local file path.
			name (Optional[str]): Optional display name. Defaults to ``None``.

		Returns:
			File: Uploaded Gemini file resource.

		Raises:
			Error: Raised when validation or upload fails.
		"""
		try:
			throw_if( 'filepath', filepath )
			if filepath != filepath.strip( ):
				raise ValueError( 'filepath contains surrounding whitespace.' )
			if name is not None:
				throw_if( 'name', name )
			self.file_path = filepath
			self.display_name = name
			self.upload_config = None
			if self.display_name is not None:
				self.upload_config = types.UploadFileConfig( display_name=self.display_name )
			self.client = self.create_client( )

			if self.upload_config is None:
				self.response = self.client.files.upload(
					file=self.file_path )
			else:
				self.response = self.client.files.upload(
					file=self.file_path,
					config=self.upload_config )

			return self.response
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Files'
			exception.method = 'upload( self, filepath: str, name: Optional[ str ]=None ) -> File'
			Logger( ).write( exception )
			raise exception

	def list_files( self ) -> List[ File ]:
		"""List Gemini Files API uploads.

		Purpose:
			List Gemini Files API uploads. Keep Cloud Storage object names out of the Gemini deletion workflow.

		Returns:
			List[File]: Uploaded files with their resource names.

		Raises:
			Error: If validation or the provider operation fails.
		"""
		try:
			self.client = self.create_client( )
			self.response = list( self.client.files.list( ) )
			self.files = [ item.name for item in self.response ]
			return self.response
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Files'
			exception.method = 'list_files( self ) -> List[ File ]'
			Logger( ).write( exception )
			raise exception
	
	def list( self, model: str='gemini-3.6-flash', top_p: float=0.8, top_k: int=50, temperature: float=0.5, frequency: float=0.0, presence: float=0.0, max_tokens: int=8192, tool_choice: str='auto', stops: Optional[ List[ str ] ]=None, tools: Optional[ List[ str ] ]=None, domains: Optional[ List[ str ] ]=None, modalities: Optional[ List[ str ] ]=None, media_resolution: str='media_resolution_medium' ) -> List[ str ]:
		"""List configured Google Cloud Storage document objects.

		Purpose:
			Preserves the existing Files wrapper contract by listing objects from the
			``jeni-financial`` bucket under the ``regulations`` prefix. The model and
			generation arguments remain accepted because they are part of the existing
			application-facing signature, but they are not provider inputs for this storage
			operation.

		Args:
			model (str): Model value retained by the wrapper. Defaults to ``'gemini-3.6-flash'``.
			top_p (float): Top-P value retained by the wrapper. Defaults to ``0.8``.
			top_k (int): Top-K value retained by the wrapper. Defaults to ``50``.
			temperature (float): Temperature value retained by the wrapper. Defaults to ``0.5``.
			frequency (float): Frequency-penalty value retained by the wrapper. Defaults to ``0.0``.
			presence (float): Presence-penalty value retained by the wrapper. Defaults to ``0.0``.
			max_tokens (int): Maximum-token value retained by the wrapper. Defaults to ``8192``.
			tool_choice (str): Tool-choice value retained by the wrapper. Defaults to ``'auto'``.
			stops (Optional[List[str]]): Stop sequences retained by the wrapper. Defaults to ``None``.
			tools (Optional[List[str]]): Tool identifiers retained by the wrapper. Defaults to ``None``.
			domains (Optional[List[str]]): Domain values retained by the wrapper. Defaults to ``None``.
			modalities (Optional[List[str]]): Response modalities retained by the wrapper. Defaults to ``None``.
			media_resolution (str): Media-resolution value retained by the wrapper. Defaults to ``'media_resolution_medium'``.

		Returns:
			List[str]: Object names under the configured regulations prefix.

		Raises:
			Error: Raised when the Google Cloud Storage listing fails.
		"""
		try:
			if stops is not None and ( not isinstance( stops, list ) or any( not isinstance( item, str ) or not item for item in stops ) ):
				raise ValueError( 'Expected nonempty stop strings.' )
			if tools is not None and not isinstance( tools, list ):
				raise TypeError( 'Expected a list for tools.' )
			if domains is not None and not isinstance( domains, list ):
				raise TypeError( 'Expected a list for domains.' )
			if modalities is not None and not isinstance( modalities, list ):
				raise TypeError( 'Expected a list for modalities.' )
			self.model = model
			self.top_p = top_p
			self.top_k = top_k
			self.temperature = temperature
			self.frequency_penalty = frequency
			self.presence_penalty = presence
			self.max_tokens = max_tokens
			self.tool_choice = tool_choice
			self.stops = stops.copy( ) if stops is not None else [ ]
			self.tools = tools.copy( ) if tools is not None else [ ]
			self.domains = domains.copy( ) if domains is not None else [ ]
			self.response_modalities = modalities.copy( ) if modalities is not None else [ ]
			self.media_resolution = media_resolution
			self.bucket_id = 'jeni-financial'
			self.prefix = 'regulations'
			self.storage_client = storage.Client( )
			self.bucket = self.storage_client.bucket(
				bucket_name=self.bucket_id )
			self.files = [
				blob.name
				for blob in self.bucket.list_blobs(
					prefix=self.prefix )
			]
			self.file_list = self.files.copy( )
			self.response = self.file_list
			return self.file_list
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Files'
			exception.method = "list( self, model: str='gemini-3.6-flash', top_p: float=0.8, top_k: int=50, temperature: float=0.5, frequency: float=0.0, presence: float=0.0, max_tokens: int=8192, tool_choice: str='auto', stops: Optional[ List[ str ] ]=None, tools: Optional[ List[ str ] ]=None, domains: Optional[ List[ str ] ]=None, modalities: Optional[ List[ str ] ]=None, media_resolution: str='media_resolution_medium' ) -> List[ str ]"
			Logger( ).write( exception )
			raise exception

	def retrieve( self, file_id: str ) -> File:
		"""Retrieve a Gemini file resource.

		Purpose:
			Fetch metadata for the specified resource without changing its contents.

		Args:
			file_id (str): Gemini file resource name.

		Returns:
			File: Retrieved Gemini file resource.

		Raises:
			Error: Raised when validation or retrieval fails.
		"""
		try:
			throw_if( 'file_id', file_id )
			if not re.fullmatch( r'files/[A-Za-z0-9_-]+', file_id ):
				raise ValueError( 'Invalid resource name for file_id.' )
			self.file_id = file_id
			self.client = self.create_client( )
			self.response = self.client.files.get(
				name=self.file_id )
			return self.response
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Files'
			exception.method = 'retrieve( self, file_id: str ) -> File'
			Logger( ).write( exception )
			raise exception

	def build_generation_config( self, temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, max_tokens: Optional[ int ]=None, stops: Optional[ List[ str ] ]=None ) -> Dict[ str, Any ]:
		"""Build an Interactions generation configuration.

		Purpose:
			Include only supported sampling, token and stop settings in document requests.

		Args:
			temperature (Optional[float]): Sampling temperature from 0 to 2. Defaults to ``None``.
			top_p (Optional[float]): Top-P sampling value. Defaults to ``None``.
			max_tokens (Optional[int]): Nonnegative output-token limit. Zero omits the limit. Defaults to ``None``.
			stops (Optional[List[str]]): Nonempty literal stop strings, including whitespace. Defaults to ``None``.

		Returns:
			Dict[str, Any]: Interactions generation configuration.

		Raises:
			Error: A sampling setting or stop sequence is invalid.
		"""
		try:
			if temperature is not None and ( type( temperature ) not in ( int, float ) or not 0 <= temperature <= 2 ):
				raise ValueError( 'Temperature must be between 0 and 2.' )
			if top_p is not None and ( type( top_p ) not in ( int, float ) or not 0 <= top_p <= 1 ):
				raise ValueError( 'Top P must be between 0 and 1.' )
			if max_tokens is not None and ( type( max_tokens ) is not int or max_tokens < 0 ):
				raise ValueError( 'Expected a nonnegative integer token limit.' )
			if stops is not None and ( not isinstance( stops, list ) or any( not isinstance( item, str ) or not item for item in stops ) ):
				raise ValueError( 'Expected a list of nonempty stop strings.' )
			self.temperature = temperature
			self.top_p = top_p
			self.max_tokens = max_tokens
			self.stops = stops.copy( ) if stops is not None else [ ]
			self.generation_config = self.sampling_config( )
			return self.generation_config
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Files'
			exception.method = 'build_generation_config( self, temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, max_tokens: Optional[ int ]=None, stops: Optional[ List[ str ] ]=None ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception

	def build_document_block( self, filepath: str ) -> Dict[ str, Any ]:
		"""Build an inline Interactions document block.

		Purpose:
			Use the file type to select text, inline PDF or image content.

		Args:
			filepath (str): Local document path.

		Returns:
			Dict[str, Any]: Interactions document content block.

		Raises:
			Error: Raised when validation or file encoding fails.
		"""
		try:
			throw_if( 'filepath', filepath )
			if filepath != filepath.strip( ):
				raise ValueError( 'filepath contains surrounding whitespace.' )
			self.file_path = filepath
			self.mime_type = self.normalize_mime_type(
				self.file_path )
			path = Path( self.file_path )
			if path.suffix.lower( ) == '.docx':
				with ZipFile( path ) as archive:
					if archive.getinfo( 'word/document.xml' ).file_size > 50_000_000:
						raise ValueError( 'Document text exceeds the inline size limit.' )
					root = ElementTree.fromstring( archive.read( 'word/document.xml' ) )
				paragraphs = [ ''.join( run.text or '' for run in paragraph.iterfind( './/{*}t' ) )
					for paragraph in root.iterfind( './/{*}p' ) ]
				document_text = '\n'.join( paragraphs )
				throw_if( 'document_text', document_text )
				return { 'type': 'text', 'text': document_text }
			if self.mime_type in ( 'text/plain', 'text/markdown', 'text/csv', 'application/json' ):
				if path.stat( ).st_size > 50_000_000:
					raise ValueError( 'File exceeds the inline limit. Use the Files API.' )
				document_text = path.read_text( encoding='utf-8-sig' )
				throw_if( 'document_text', document_text )
				return { 'type': 'text', 'text': document_text }
			if self.mime_type == 'application/pdf':
				kind = 'document'
			elif self.mime_type in ( 'image/png', 'image/jpeg', 'image/webp' ):
				kind = 'image'
			else:
				raise ValueError( f'Unsupported inline document: {self.mime_type}' )
			if path.stat( ).st_size > 50_000_000:
				raise ValueError( 'File exceeds the inline limit. Use the Files API.' )
			file_bytes = path.read_bytes( )
			throw_if( 'file_bytes', file_bytes )
			file_data = base64.b64encode( file_bytes ).decode( 'utf-8' )
			return { 'type': kind, 'data': file_data, 'mime_type': self.mime_type }
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Files'
			exception.method = 'build_document_block( self, filepath: str ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception

	def execute_document_interaction( self, prompt: str, filepaths: List[ str ], model: str, temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, frequency: Optional[ float ]=None, presence: Optional[ float ]=None, max_tokens: Optional[ int ]=None, stops: Optional[ List[ str ] ]=None, instruct: Optional[ str ]=None ) -> str:
		"""Execute a document Interaction.

		Purpose:
			Submit the supplied local files together with the prompt and return the generated text.

		Args:
			prompt (str): Document instruction or question.
			filepaths (List[str]): Local document paths.
			model (str): Gemini model identifier.
			temperature (Optional[float]): Sampling temperature from 0 to 2. Defaults to ``None``.
			top_p (Optional[float]): Top-P sampling value. Defaults to ``None``.
			frequency (Optional[float]): Compatibility frequency-penalty value. Defaults to ``None``.
			presence (Optional[float]): Compatibility presence-penalty value. Defaults to ``None``.
			max_tokens (Optional[int]): Nonnegative output-token limit. Zero omits the limit. Defaults to ``None``.
			stops (Optional[List[str]]): Nonempty literal stop strings, including whitespace. Defaults to ``None``.
			instruct (Optional[str]): Optional system instruction. Defaults to ``None``.

		Returns:
			str: Generated document response.

		Raises:
			Error: Raised when validation, request construction, or execution fails.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'filepaths', filepaths )
			throw_if( 'model', model )
			if model != model.strip( ):
				raise ValueError( 'model contains surrounding whitespace.' )
			if stops is not None and ( not isinstance( stops, list ) or any( not isinstance( item, str ) or not item for item in stops ) ):
				raise ValueError( 'Expected nonempty stop strings.' )
			if temperature is not None and ( type( temperature ) not in ( int, float ) or not 0 <= temperature <= 2 ):
				raise ValueError( 'Temperature must be between 0 and 2.' )
			if top_p is not None and ( type( top_p ) not in ( int, float ) or not 0 <= top_p <= 1 ):
				raise ValueError( 'Top P must be between 0 and 1.' )
			if max_tokens is not None and ( type( max_tokens ) is not int or max_tokens < 0 ):
				raise ValueError( 'Expected a nonnegative token limit.' )
			self.prompt = prompt
			for filepath in filepaths:
				throw_if( 'filepath', filepath )
				if not isinstance( filepath, str ) or filepath != filepath.strip( ):
					raise ValueError( 'Invalid document path.' )
			self.file_paths = filepaths.copy( )
			if model not in self.model_options:
				raise ValueError( 'Unsupported model.' )
			self.model = model
			if frequency is not None:
				throw_if( 'frequency', frequency )
				if type( frequency ) not in ( int, float ) or frequency != 0:
					raise ValueError( 'frequency must be zero.' )
			if presence is not None:
				throw_if( 'presence', presence )
				if type( presence ) not in ( int, float ) or presence != 0:
					raise ValueError( 'presence must be zero.' )
			self.frequency_penalty = frequency
			self.presence_penalty = presence
			self.instructions = instruct
			blocks = [
				{ 'type': 'text', 'text': self.prompt },
			]

			for filepath in self.file_paths:
				blocks.append( self.build_document_block( filepath ) )
			if sum( len( block.get( 'data', '' ) ) + len( block.get( 'text', '' ).encode( 'utf-8' ) )
					for block in blocks ) > 99_000_000:
				raise ValueError( 'Combined document content exceeds the inline budget. Use the Files API.' )

			self.temperature = temperature
			self.top_p = top_p
			self.max_tokens = max_tokens
			self.stops = stops.copy( ) if stops is not None else [ ]
			self.contents = blocks
			self.generation_config = self.build_generation_config(
				temperature=self.temperature,
				top_p=self.top_p,
				max_tokens=self.max_tokens,
				stops=self.stops )
			self.client = self.create_client( )
			self.request = {
				'model': self.model,
				'input': self.contents,
				'response_format': { 'type': 'text' },
				'store': False,
			}

			if self.instructions:
				self.request[ 'system_instruction' ] = self.instructions

			if self.generation_config:
				self.request[ 'generation_config' ] = self.generation_config

			self.interaction = self.client.interactions.create(
				**self.request )
			self.response = self.interaction
			self.content_response = self.interaction
			output_text = ( self.interaction.output_text or '' ).strip( )
			throw_if( 'output_text', output_text )
			self.output_text = output_text
			return self.output_text
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Files'
			exception.method = 'execute_document_interaction( self, prompt: str, filepaths: List[ str ], model: str, temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, frequency: Optional[ float ]=None, presence: Optional[ float ]=None, max_tokens: Optional[ int ]=None, stops: Optional[ List[ str ] ]=None, instruct: Optional[ str ]=None ) -> str'
			Logger( ).write( exception )
			raise exception

	def summarize( self, prompt: str, filepath: str, model: str='gemini-3.6-flash', temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, frequency: Optional[ float ]=None, presence: Optional[ float ]=None, max_tokens: Optional[ int ]=None, stops: Optional[ List[ str ] ]=None, instruct: Optional[ str ]=None ) -> str:
		"""Summarize a local document through Interactions.

		Purpose:
			Supply the local document to the selected model for summarization.

		Args:
			prompt (str): Question or instruction for the model.
			filepath (str): Local document path.
			model (str): Gemini model identifier. Defaults to 'gemini-3.6-flash'.
			temperature (Optional[float]): Optional sampling temperature. Defaults to None.
			top_p (Optional[float]): Optional nucleus sampling probability. Defaults to None.
			frequency (Optional[float]): Compatibility parameter. Use zero or omit. Defaults to None.
			presence (Optional[float]): Compatibility parameter. Use zero or omit. Defaults to None.
			max_tokens (Optional[int]): Output token limit. Zero uses the model default. Defaults to None.
			stops (Optional[List[str]]): Optional stop sequences. Defaults to None.
			instruct (Optional[str]): Optional system instructions. Defaults to None.

		Returns:
			str: Generated text for the supplied prompt.

		Raises:
			Error: If input validation or generation fails.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'filepath', filepath )
			if filepath != filepath.strip( ):
				raise ValueError( 'filepath contains surrounding whitespace.' )
			throw_if( 'model', model )
			if not isinstance( model, str ) or model != model.strip( ):
				raise ValueError( 'Invalid model identifier.' )
			if stops is not None and ( not isinstance( stops, list ) or any( not isinstance( item, str ) or not item for item in stops ) ):
				raise ValueError( 'Expected nonempty stop strings.' )
			if temperature is not None and ( type( temperature ) not in ( int, float ) or not 0 <= temperature <= 2 ):
				raise ValueError( 'Temperature must be between 0 and 2.' )
			if top_p is not None and ( type( top_p ) not in ( int, float ) or not 0 <= top_p <= 1 ):
				raise ValueError( 'Top P must be between 0 and 1.' )
			if max_tokens is not None and ( type( max_tokens ) is not int or max_tokens < 0 ):
				raise ValueError( 'Expected a nonnegative token limit.' )
			self.file_path = filepath
			self.prompt = prompt
			if model not in self.model_options:
				raise ValueError( 'Unsupported model.' )
			self.model = model
			self.temperature = temperature
			self.top_p = top_p
			self.frequency_penalty = frequency
			self.presence_penalty = presence
			self.max_tokens = max_tokens
			self.stops = stops.copy( ) if stops is not None else [ ]
			self.instructions = instruct
			return self.execute_document_interaction(
				prompt=self.prompt,
				filepaths=[ self.file_path ],
				model=self.model,
				temperature=self.temperature,
				top_p=self.top_p,
				frequency=self.frequency_penalty,
				presence=self.presence_penalty,
				max_tokens=self.max_tokens,
				stops=self.stops,
				instruct=self.instructions )
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Files'
			exception.method = "summarize( self, prompt: str, filepath: str, model: str='gemini-3.6-flash', temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, frequency: Optional[ float ]=None, presence: Optional[ float ]=None, max_tokens: Optional[ int ]=None, stops: Optional[ List[ str ] ]=None, instruct: Optional[ str ]=None ) -> str"
			Logger( ).write( exception )
			raise exception

	def search( self, prompt: str, filepath: str, model: str='gemini-3.6-flash', temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, frequency: Optional[ float ]=None, presence: Optional[ float ]=None, max_tokens: Optional[ int ]=None, stops: Optional[ List[ str ] ]=None, instruct: Optional[ str ]=None ) -> str:
		"""Answer a question about a local document through Interactions.

		Purpose:
			Answer the prompt using the supplied local document.

		Args:
			prompt (str): Question or instruction for the model.
			filepath (str): Local document path.
			model (str): Gemini model identifier. Defaults to 'gemini-3.6-flash'.
			temperature (Optional[float]): Optional sampling temperature. Defaults to None.
			top_p (Optional[float]): Optional nucleus sampling probability. Defaults to None.
			frequency (Optional[float]): Compatibility parameter. Use zero or omit. Defaults to None.
			presence (Optional[float]): Compatibility parameter. Use zero or omit. Defaults to None.
			max_tokens (Optional[int]): Output token limit. Zero uses the model default. Defaults to None.
			stops (Optional[List[str]]): Optional stop sequences. Defaults to None.
			instruct (Optional[str]): Optional system instructions. Defaults to None.

		Returns:
			str: Generated text for the supplied prompt.

		Raises:
			Error: If input validation or generation fails.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'filepath', filepath )
			if filepath != filepath.strip( ):
				raise ValueError( 'filepath contains surrounding whitespace.' )
			throw_if( 'model', model )
			if not isinstance( model, str ) or model != model.strip( ):
				raise ValueError( 'Invalid model identifier.' )
			if stops is not None and ( not isinstance( stops, list ) or any( not isinstance( item, str ) or not item for item in stops ) ):
				raise ValueError( 'Expected nonempty stop strings.' )
			if temperature is not None and ( type( temperature ) not in ( int, float ) or not 0 <= temperature <= 2 ):
				raise ValueError( 'Temperature must be between 0 and 2.' )
			if top_p is not None and ( type( top_p ) not in ( int, float ) or not 0 <= top_p <= 1 ):
				raise ValueError( 'Top P must be between 0 and 1.' )
			if max_tokens is not None and ( type( max_tokens ) is not int or max_tokens < 0 ):
				raise ValueError( 'Expected a nonnegative token limit.' )
			self.file_path = filepath
			self.prompt = prompt
			if model not in self.model_options:
				raise ValueError( 'Unsupported model.' )
			self.model = model
			self.temperature = temperature
			self.top_p = top_p
			self.frequency_penalty = frequency
			self.presence_penalty = presence
			self.max_tokens = max_tokens
			self.stops = stops.copy( ) if stops is not None else [ ]
			self.instructions = instruct
			return self.execute_document_interaction(
				prompt=self.prompt,
				filepaths=[ self.file_path ],
				model=self.model,
				temperature=self.temperature,
				top_p=self.top_p,
				frequency=self.frequency_penalty,
				presence=self.presence_penalty,
				max_tokens=self.max_tokens,
				stops=self.stops,
				instruct=self.instructions )
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Files'
			exception.method = "search( self, prompt: str, filepath: str, model: str='gemini-3.6-flash', temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, frequency: Optional[ float ]=None, presence: Optional[ float ]=None, max_tokens: Optional[ int ]=None, stops: Optional[ List[ str ] ]=None, instruct: Optional[ str ]=None ) -> str"
			Logger( ).write( exception )
			raise exception

	def survey( self, prompt: str, filepaths: List[ str ], model: str='gemini-3.6-flash', temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, frequency: Optional[ float ]=None, presence: Optional[ float ]=None, max_tokens: Optional[ int ]=None, stops: Optional[ List[ str ] ]=None ) -> str:
		"""Analyze multiple local documents through Interactions.

		Purpose:
			Pass multiple documents to the same stateless request for comparison.

		Args:
			prompt (str): Question or instruction for the model.
			filepaths (List[str]): Nonempty list of local document paths.
			model (str): Gemini model identifier. Defaults to 'gemini-3.6-flash'.
			temperature (Optional[float]): Optional sampling temperature. Defaults to None.
			top_p (Optional[float]): Optional nucleus sampling probability. Defaults to None.
			frequency (Optional[float]): Compatibility parameter. Use zero or omit. Defaults to None.
			presence (Optional[float]): Compatibility parameter. Use zero or omit. Defaults to None.
			max_tokens (Optional[int]): Output token limit. Zero uses the model default. Defaults to None.
			stops (Optional[List[str]]): Optional stop sequences. Defaults to None.

		Returns:
			str: Generated text for the supplied prompt.

		Raises:
			Error: If input validation or generation fails.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'filepaths', filepaths )
			throw_if( 'model', model )
			if not isinstance( model, str ) or model != model.strip( ):
				raise ValueError( 'Invalid model identifier.' )
			if stops is not None and ( not isinstance( stops, list ) or any( not isinstance( item, str ) or not item for item in stops ) ):
				raise ValueError( 'Expected nonempty stop strings.' )
			if temperature is not None and ( type( temperature ) not in ( int, float ) or not 0 <= temperature <= 2 ):
				raise ValueError( 'Temperature must be between 0 and 2.' )
			if top_p is not None and ( type( top_p ) not in ( int, float ) or not 0 <= top_p <= 1 ):
				raise ValueError( 'Top P must be between 0 and 1.' )
			if max_tokens is not None and ( type( max_tokens ) is not int or max_tokens < 0 ):
				raise ValueError( 'Expected a nonnegative token limit.' )
			self.prompt = prompt
			for filepath in filepaths:
				throw_if( 'filepath', filepath )
				if not isinstance( filepath, str ) or filepath != filepath.strip( ):
					raise ValueError( 'Invalid document path.' )
			self.file_paths = filepaths.copy( )
			if model not in self.model_options:
				raise ValueError( 'Unsupported model.' )
			self.model = model
			self.temperature = temperature
			self.top_p = top_p
			self.frequency_penalty = frequency
			self.presence_penalty = presence
			self.max_tokens = max_tokens
			self.stops = stops.copy( ) if stops is not None else [ ]
			return self.execute_document_interaction(
				prompt=self.prompt,
				filepaths=self.file_paths,
				model=self.model,
				temperature=self.temperature,
				top_p=self.top_p,
				frequency=self.frequency_penalty,
				presence=self.presence_penalty,
				max_tokens=self.max_tokens,
				stops=self.stops,
				instruct=None )
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Files'
			exception.method = "survey( self, prompt: str, filepaths: List[ str ], model: str='gemini-3.6-flash', temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, frequency: Optional[ float ]=None, presence: Optional[ float ]=None, max_tokens: Optional[ int ]=None, stops: Optional[ List[ str ] ]=None ) -> str"
			Logger( ).write( exception )
			raise exception

	def execute_grounded_interaction( self, prompt: str, model: str, tool_type: str, temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, frequency: Optional[ float ]=None, presence: Optional[ float ]=None, max_tokens: Optional[ int ]=None, stops: Optional[ List[ str ] ]=None, instruct: Optional[ str ]=None ) -> str:
		"""Execute a Google Search or Google Maps Interaction.

		Purpose:
			Use the selected Google tool to ground a stateless text request.

		Args:
			prompt (str): Question or instruction for the model.
			model (str): Gemini model identifier.
			tool_type (str): Google Search or Google Maps tool identifier.
			temperature (Optional[float]): Optional sampling temperature. Defaults to None.
			top_p (Optional[float]): Optional nucleus sampling probability. Defaults to None.
			frequency (Optional[float]): Compatibility parameter. Use zero or omit. Defaults to None.
			presence (Optional[float]): Compatibility parameter. Use zero or omit. Defaults to None.
			max_tokens (Optional[int]): Output token limit. Zero uses the model default. Defaults to None.
			stops (Optional[List[str]]): Optional stop sequences. Defaults to None.
			instruct (Optional[str]): Optional system instructions. Defaults to None.

		Returns:
			str: Generated text for the supplied prompt.

		Raises:
			Error: If input validation or generation fails.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'model', model )
			if model != model.strip( ):
				raise ValueError( 'model contains surrounding whitespace.' )
			throw_if( 'tool_type', tool_type )
			if tool_type != tool_type.strip( ):
				raise ValueError( 'tool_type contains surrounding whitespace.' )
			if tool_type not in (
					'google_search', 'google_maps' ):
				raise ValueError(
					f'Unsupported grounding tool: {tool_type}' )
			if stops is not None and ( not isinstance( stops, list ) or any( not isinstance( item, str ) or not item for item in stops ) ):
				raise ValueError( 'Expected nonempty stop strings.' )
			self.prompt = prompt
			if model not in self.model_options:
				raise ValueError( 'Unsupported model.' )
			self.model = model
			self.tool_type = tool_type
			if frequency is not None:
				throw_if( 'frequency', frequency )
				if type( frequency ) not in ( int, float ) or frequency != 0:
					raise ValueError( 'frequency must be zero.' )
			if presence is not None:
				throw_if( 'presence', presence )
				if type( presence ) not in ( int, float ) or presence != 0:
					raise ValueError( 'presence must be zero.' )
			self.frequency_penalty = frequency
			self.presence_penalty = presence
			self.instructions = instruct

			self.temperature = temperature
			self.top_p = top_p
			self.max_tokens = max_tokens
			self.stops = stops.copy( ) if stops is not None else [ ]
			self.generation_config = self.build_generation_config(
				temperature=self.temperature,
				top_p=self.top_p,
				max_tokens=self.max_tokens,
				stops=self.stops )
			self.client = self.create_client( )
			self.request = {
				'model': self.model,
				'input': self.prompt,
				'tools': [ { 'type': self.tool_type } ],
				'response_format': { 'type': 'text' },
				'store': False,
			}

			if self.instructions:
				self.request[ 'system_instruction' ] = self.instructions

			if self.generation_config:
				self.request[ 'generation_config' ] = self.generation_config

			self.interaction = self.client.interactions.create(
				**self.request )
			self.response = self.interaction
			self.content_response = self.interaction
			output_text = ( self.interaction.output_text or '' ).strip( )
			throw_if( 'output_text', output_text )
			self.output_text = output_text
			return self.output_text
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Files'
			exception.method = 'execute_grounded_interaction( self, prompt: str, model: str, tool_type: str, temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, frequency: Optional[ float ]=None, presence: Optional[ float ]=None, max_tokens: Optional[ int ]=None, stops: Optional[ List[ str ] ]=None, instruct: Optional[ str ]=None ) -> str'
			Logger( ).write( exception )
			raise exception

	def web_search( self, prompt: str, model: str='gemini-3.6-flash', temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, frequency: Optional[ float ]=None, presence: Optional[ float ]=None, max_tokens: Optional[ int ]=None, stops: Optional[ List[ str ] ]=None, instruct: Optional[ str ]=None ) -> str:
		"""Generate a Google Search-grounded response.

		Purpose:
			Use Google Search to ground the requested answer.

		Args:
			prompt (str): Question or instruction for the model.
			model (str): Gemini model identifier. Defaults to 'gemini-3.6-flash'.
			temperature (Optional[float]): Optional sampling temperature. Defaults to None.
			top_p (Optional[float]): Optional nucleus sampling probability. Defaults to None.
			frequency (Optional[float]): Compatibility parameter. Use zero or omit. Defaults to None.
			presence (Optional[float]): Compatibility parameter. Use zero or omit. Defaults to None.
			max_tokens (Optional[int]): Output token limit. Zero uses the model default. Defaults to None.
			stops (Optional[List[str]]): Optional stop sequences. Defaults to None.
			instruct (Optional[str]): Optional system instructions. Defaults to None.

		Returns:
			str: Generated text for the supplied prompt.

		Raises:
			Error: If input validation or generation fails.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'model', model )
			if not isinstance( model, str ) or model != model.strip( ):
				raise ValueError( 'Invalid model identifier.' )
			if stops is not None and ( not isinstance( stops, list ) or any( not isinstance( item, str ) or not item for item in stops ) ):
				raise ValueError( 'Expected nonempty stop strings.' )
			if temperature is not None and ( type( temperature ) not in ( int, float ) or not 0 <= temperature <= 2 ):
				raise ValueError( 'Temperature must be between 0 and 2.' )
			if top_p is not None and ( type( top_p ) not in ( int, float ) or not 0 <= top_p <= 1 ):
				raise ValueError( 'Top P must be between 0 and 1.' )
			if max_tokens is not None and ( type( max_tokens ) is not int or max_tokens < 0 ):
				raise ValueError( 'Expected a nonnegative token limit.' )
			self.prompt = prompt
			if model not in self.model_options:
				raise ValueError( 'Unsupported model.' )
			self.model = model
			self.temperature = temperature
			self.top_p = top_p
			self.frequency_penalty = frequency
			self.presence_penalty = presence
			self.max_tokens = max_tokens
			self.stops = stops.copy( ) if stops is not None else [ ]
			self.instructions = instruct
			return self.execute_grounded_interaction(
				prompt=self.prompt,
				model=self.model,
				tool_type='google_search',
				temperature=self.temperature,
				top_p=self.top_p,
				frequency=self.frequency_penalty,
				presence=self.presence_penalty,
				max_tokens=self.max_tokens,
				stops=self.stops,
				instruct=self.instructions )
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Files'
			exception.method = "web_search( self, prompt: str, model: str='gemini-3.6-flash', temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, frequency: Optional[ float ]=None, presence: Optional[ float ]=None, max_tokens: Optional[ int ]=None, stops: Optional[ List[ str ] ]=None, instruct: Optional[ str ]=None ) -> str"
			Logger( ).write( exception )
			raise exception

	def search_maps( self, prompt: str, model: str='gemini-3.6-flash',
		temperature: Optional[ float ]=None, top_p: Optional[ float ]=None,
		frequency: Optional[ float ]=None, presence: Optional[ float ]=None,
		max_tokens: Optional[ int ]=None, stops: Optional[ List[ str ] ]=None,
		instruct: Optional[ str ]=None ) -> str:
		"""Generate a Google Maps-grounded response.

		Purpose:
			Use Google Maps to ground the requested answer.

		Args:
			prompt (str): Question or instruction for the model.
			model (str): Gemini model identifier. Defaults to 'gemini-3.6-flash'.
			temperature (Optional[float]): Optional sampling temperature. Defaults to None.
			top_p (Optional[float]): Optional nucleus sampling probability. Defaults to None.
			frequency (Optional[float]): Compatibility parameter. Use zero or omit. Defaults to None.
			presence (Optional[float]): Compatibility parameter. Use zero or omit. Defaults to None.
			max_tokens (Optional[int]): Output token limit. Zero uses the model default. Defaults to None.
			stops (Optional[List[str]]): Optional stop sequences. Defaults to None.
			instruct (Optional[str]): Optional system instructions. Defaults to None.

		Returns:
			str: Generated text for the supplied prompt.

		Raises:
			Error: If input validation or generation fails.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'model', model )
			if not isinstance( model, str ) or model != model.strip( ):
				raise ValueError( 'Invalid model identifier.' )
			if stops is not None and ( not isinstance( stops, list ) or any( not isinstance( item, str ) or not item for item in stops ) ):
				raise ValueError( 'Expected nonempty stop strings.' )
			if temperature is not None and ( type( temperature ) not in ( int, float ) or not 0 <= temperature <= 2 ):
				raise ValueError( 'Temperature must be between 0 and 2.' )
			if top_p is not None and ( type( top_p ) not in ( int, float ) or not 0 <= top_p <= 1 ):
				raise ValueError( 'Top P must be between 0 and 1.' )
			if max_tokens is not None and ( type( max_tokens ) is not int or max_tokens < 0 ):
				raise ValueError( 'Expected a nonnegative token limit.' )
			self.prompt = prompt
			if model not in self.model_options:
				raise ValueError( 'Unsupported model.' )
			self.model = model
			self.temperature = temperature
			self.top_p = top_p
			self.frequency_penalty = frequency
			self.presence_penalty = presence
			self.max_tokens = max_tokens
			self.stops = stops.copy( ) if stops is not None else [ ]
			self.instructions = instruct
			return self.execute_grounded_interaction(
				prompt=self.prompt,
				model=self.model,
				tool_type='google_maps',
				temperature=self.temperature,
				top_p=self.top_p,
				frequency=self.frequency_penalty,
				presence=self.presence_penalty,
				max_tokens=self.max_tokens,
				stops=self.stops,
				instruct=self.instructions )
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Files'
			exception.method = "search_maps( self, prompt: str, model: str='gemini-3.6-flash', temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, frequency: Optional[ float ]=None, presence: Optional[ float ]=None, max_tokens: Optional[ int ]=None, stops: Optional[ List[ str ] ]=None, instruct: Optional[ str ]=None ) -> str"
			Logger( ).write( exception )
			raise exception

	def delete( self, file_id: str ) -> bool:
		"""Delete a Gemini file resource.

		Purpose:
			Remove the specified resource using its provider identifier.

		Args:
			file_id (str): Gemini file resource name.

		Returns:
			bool: True after successful deletion.

		Raises:
			Error: Raised when validation or deletion fails.
		"""
		try:
			throw_if( 'file_id', file_id )
			if not re.fullmatch( r'files/[A-Za-z0-9_-]+', file_id ):
				raise ValueError( 'Invalid resource name for file_id.' )
			self.file_id = file_id
			self.client = self.create_client( )
			self.response = self.client.files.delete(
				name=self.file_id )
			return True
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Files'
			exception.method = 'delete( self, file_id: str ) -> bool'
			Logger( ).write( exception )
			raise exception

class FileSearch( Gemini ):
	"""Gemini File Search Store wrapper.

	Purpose:
		Manages File Search Store resources used by retrieval-augmented workflows. The class
		creates, retrieves, lists, deletes, and refreshes store mappings without performing
		provider operations from the constructor.

	Attributes:
		client (Optional[genai.Client]): Active Google Gen AI client.
		response (Optional[Any]): Most recent File Search Store response.
		store_id (Optional[str]): Active File Search Store resource name.
		store_name (Optional[str]): Active File Search Store display name.
		collections (Dict[str, str]): Display-name to resource-name mapping.
		stores (List[FileSearchStore]): Cached File Search Store resources.
		file_path (Optional[str]): Local document being indexed.
		display_name (Optional[str]): Source filename displayed in retrieval results.
		operation (Optional[types.UploadToFileSearchStoreOperation]): Current indexing operation.
		force (bool): Explicit deletion flag for the store.
	"""

	client: Optional[ genai.Client ]
	response: Optional[ Any ]
	store_id: Optional[ str ]
	store_name: Optional[ str ]
	collections: Dict[ str, str ]
	stores: List[ FileSearchStore ]
	file_path: Optional[ str ]
	display_name: Optional[ str ]
	operation: Optional[ types.UploadToFileSearchStoreOperation ]
	force: bool

	def __init__( self ) -> None:
		"""Initialize the File Search Store wrapper.

		Purpose:
			Initializes local File Search Store state without creating a provider client or
			performing network operations.

		Returns:
			None: This method initializes object state through side effects.
		"""
		super( ).__init__( )
		self.client = None
		self.response = None
		self.store_id = None
		self.store_name = None
		self.collections = { }
		self.stores = [ ]
		self.file_path = None
		self.display_name = None
		self.operation = None
		self.force = False

	def create_client( self ) -> genai.Client:
		"""Create the Google Gen AI client.

		Purpose:
			Create the Developer API client with the credential captured at construction.

		Returns:
			genai.Client: Configured provider client.

		Raises:
			Error: Raised when API-key validation or client creation fails.
		"""
		try:
			throw_if( 'api_key', self.api_key )
			if self.api_key != self.api_key.strip( ):
				raise ValueError( 'api_key contains surrounding whitespace.' )
			self.client = genai.Client( vertexai=False, api_key=self.api_key )
			return self.client
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'FileSearch'
			exception.method = 'create_client( self ) -> genai.Client'
			Logger( ).write( exception )
			raise exception

	def refresh_collections( self ) -> Dict[ str, str ]:
		"""Refresh the File Search Store mapping.

		Purpose:
			Rebuild the display-name mapping from the current provider listing.

		Returns:
			Dict[str, str]: Display-name to resource-name mapping.

		Raises:
			Error: Raised when the File Search Store listing fails.
		"""
		try:
			self.client = self.create_client( )
			collections = { }
			stores = list(
				self.client.file_search_stores.list( ) )

			for store in stores:
				self.display_name = store.display_name
				resource_name = store.name

				if not resource_name:
					continue

				label = ( self.display_name or resource_name ).strip( )
				while label in collections:
					label = f'{label} ({resource_name})'
				collections[ label ] = resource_name

			self.stores = stores
			self.collections = collections
			return self.collections
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'FileSearch'
			exception.method = 'refresh_collections( self ) -> Dict[ str, str ]'
			Logger( ).write( exception )
			raise exception

	def create( self, name: str ) -> FileSearchStore:
		"""Create a File Search Store.

		Purpose:
			Create the requested resource and return its provider metadata.

		Args:
			name (str): File Search Store display name.

		Returns:
			FileSearchStore: Created File Search Store.

		Raises:
			Error: Raised when validation or creation fails.
		"""
		try:
			throw_if( 'name', name )
			if name != name.strip( ):
				raise ValueError( 'name contains surrounding whitespace.' )
			self.store_name = name
			self.client = self.create_client( )
			self.response = self.client.file_search_stores.create(
				config={ 'display_name': self.store_name } )
			self.refresh_collections( )
			return self.response
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'FileSearch'
			exception.method = 'create( self, name: str ) -> FileSearchStore'
			Logger( ).write( exception )
			raise exception

	def retrieve( self, store_id: str ) -> FileSearchStore:
		"""Retrieve a File Search Store.

		Purpose:
			Fetch metadata for the specified resource without changing its contents.

		Args:
			store_id (str): File Search Store resource name.

		Returns:
			FileSearchStore: Retrieved File Search Store.

		Raises:
			Error: Raised when validation or retrieval fails.
		"""
		try:
			throw_if( 'store_id', store_id )
			if not re.fullmatch( r'fileSearchStores/[A-Za-z0-9_-]+', store_id ):
				raise ValueError( 'Invalid resource name for store_id.' )
			self.store_id = store_id
			self.client = self.create_client( )
			self.response = self.client.file_search_stores.get(
				name=self.store_id )
			return self.response
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'FileSearch'
			exception.method = 'retrieve( self, store_id: str ) -> FileSearchStore'
			Logger( ).write( exception )
			raise exception

	def list( self ) -> List[ FileSearchStore ]:
		"""List File Search Stores.

		Purpose:
			Return all available resources using the SDK pagination iterator.

		Returns:
			List[FileSearchStore]: Available File Search Store resources.

		Raises:
			Error: Raised when listing fails.
		"""
		try:
			self.refresh_collections( )
			return self.stores.copy( )
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'FileSearch'
			exception.method = 'list( self ) -> List[ FileSearchStore ]'
			Logger( ).write( exception )
			raise exception

	def upload( self, path: str, store_id: str, name: str="" ) -> str:
		"""Index a local document in the selected store.

		Purpose:
			Index a local document in the selected store. Wait for completion before exposing the indexed resource name.

		Args:
			path (str): Local file path.
			store_id (str): File Search Store resource name.
			name (str): Display name, defaulting to the local filename.

		Returns:
			str: Indexed document resource name.

		Raises:
			Error: If validation or the provider operation fails.
		"""
		try:
			throw_if( 'path', path )
			if path != path.strip( ):
				raise ValueError( 'path contains surrounding whitespace.' )
			throw_if( 'store_id', store_id )
			if not re.fullmatch( r'fileSearchStores/[A-Za-z0-9_-]+', store_id ):
				raise ValueError( 'Invalid resource name for store_id.' )
			if not Path( path ).is_file( ):
				raise ValueError( 'Select a local file.' )
			if name != '':
				throw_if( 'name', name )
			self.file_path = path
			self.store_id = store_id
			self.display_name = name or Path( self.file_path ).name
			self.client = self.create_client( )
			self.operation = self.client.file_search_stores.upload_to_file_search_store(
				file_search_store_name=self.store_id, file=self.file_path, config={ 'display_name': self.display_name } )
			deadline = time.monotonic( ) + 300
			while not self.operation.done:
				if time.monotonic( ) >= deadline:
					raise TimeoutError( f'Indexing still pending: {self.operation.name}' )
				time.sleep( 2 )
				self.operation = self.client.operations.get( self.operation )
			if self.operation.error:
				raise RuntimeError( self.operation.error )
			self.response = self.operation.response
			if not self.response or not self.response.document_name:
				raise ValueError( 'Missing indexed document name.' )
			return self.response.document_name
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'FileSearch'
			exception.method = 'upload( self, path: str, store_id: str, name: str="" ) -> str'
			Logger( ).write( exception )
			raise exception
	
	def delete( self, store_id: str, force: bool=True ) -> bool:
		"""Delete a File Search Store.

		Purpose:
			Remove the specified resource using its provider identifier.

		Args:
			store_id (str): File Search Store resource name.
			force (bool): Whether to delete contained documents. Defaults to ``True``.

		Returns:
			bool: True after successful deletion.

		Raises:
			Error: Raised when validation or deletion fails.
		"""
		try:
			throw_if( 'store_id', store_id )
			if not re.fullmatch( r'fileSearchStores/[A-Za-z0-9_-]+', store_id ):
				raise ValueError( 'Invalid resource name for store_id.' )
			throw_if( 'force', force )
			self.store_id = store_id
			self.force = force
			self.client = self.create_client( )
			self.client.file_search_stores.delete(
				name=self.store_id,
				config={ 'force': self.force } )
			self.refresh_collections( )
			return True
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'FileSearch'
			exception.method = 'delete( self, store_id: str, force: bool=True ) -> bool'
			Logger( ).write( exception )
			raise exception

class CloudBuckets( Gemini ):
	"""Google Cloud Storage bucket wrapper.

	Purpose:
		Manages Google Cloud Storage objects and executes Google Search and Google Maps
		grounded model requests through the Gemini Interactions API.

	Attributes:
		project_id (Optional[str]): Google Cloud project identifier.
		bucket_name (Optional[str]): Active bucket name.
		object_name (Optional[str]): Active object name.
		file_path (Optional[str]): Active local file path.
		file_ids (List[str]): Cached file identifiers.
		store_ids (List[str]): Cached store identifiers.
		client (Optional[storage.Client]): Active Google Cloud Storage client.
		bucket (Optional[storage.Bucket]): Active bucket.
		response (Optional[Any]): Most recent storage or Interactions response.
		interaction (Optional[interactions.Interaction]): Most recent Gemini Interaction.
		collections (Dict[str, str]): Named bucket and prefix mappings.
		listed_documents (Dict[str, Optional[str]]): Object IDs from the most recent bucket listing.
		documents (Dict[str, str]): Named document mappings.
		blob (Optional[Blob]): Selected storage object.
		blobs (List[Blob]): Listed storage objects.
		genai_client (Optional[genai.Client]): Client for grounded requests.
		generation_config (Dict[str, Any]): Validated generation settings.
		output_text (str): Latest generated text.
		request (Dict[str, Any]): Prepared Interactions request.
		tool_type (Optional[str]): Selected grounding tool.
	"""

	project_id: Optional[ str ]
	bucket_name: Optional[ str ]
	object_name: Optional[ str ]
	file_path: Optional[ str ]
	file_ids: List[ str ]
	store_ids: List[ str ]
	client: Optional[ storage.Client ]
	bucket: Optional[ storage.Bucket ]
	response: Optional[ Any ]
	interaction: Optional[ interactions.Interaction ]
	collections: Dict[ str, str ]
	listed_documents: Dict[ str, Optional[ str ] ]
	documents: Dict[ str, str ]
	blob: Optional[ Blob ]
	blobs: List[ Blob ]
	genai_client: Optional[ genai.Client ]
	generation_config: Dict[ str, Any ]
	output_text: str
	request: Dict[ str, Any ]
	tool_type: Optional[ str ]

	def __init__( self ) -> None:
		"""Initialize the Google Cloud Storage wrapper.

		Purpose:
			Initializes local bucket, object, collection, and response state without creating
			clients or performing network operations.

		Returns:
			None: This method initializes object state through side effects.
		"""
		super( ).__init__( )
		self.project_id = cfg.SESSION_PROJECT.get( ) or cfg.GOOGLE_CLOUD_PROJECT_ID
		self.bucket_name = None
		self.object_name = None
		self.file_path = None
		self.file_ids = [ ]
		self.store_ids = [ ]
		self.client = None
		self.bucket = None
		self.response = None
		self.interaction = None
		self.collections = {
			'Federal Financial Data': 'jeni-financial/data',
			'Federal Financial Regulations': 'jeni-financial/regulations',
			'DoW Financial Data': 'jeni-dow/budget/data',
			'DoW Financial Regulations': 'jeni-dow/budget/regulations',
			'DoA Financial Data': 'jenni-doa/Financial Data',
		}
		self.listed_documents = { }
		self.documents = {
			'Account_Balances.csv': 'file-U6wFeRGSeg38Db5uJzo5sj',
			'SF133.csv': 'file-32s641QK1Xb5QUatY3zfWF',
			'Authority.csv': 'file-Qi2rw2QsdxKBX1iiaQxY3m',
			'Outlays.csv': 'file-GHEwSWR7ezMvHrQ3X648wn',
		}
		self.blob = None
		self.blobs = [ ]
		self.genai_client = None
		self.generation_config = { }
		self.output_text = ''
		self.request = { }
		self.tool_type = None

	@property
	def model_options( self ) -> List[ str ]:
		"""Return supported grounded-generation models.

		Purpose:
			Restrict model selections to the generation models configured for this workflow.

		Returns:
			List[str]: Supported Gemini model identifiers.
		"""
		return [ 'gemini-3.6-flash', 'gemini-3.1-pro-preview', 'gemini-3.5-flash-lite', 'gemini-2.5-flash-lite' ]

	@property
	def media_options( self ) -> List[ str ]:
		"""Return supported media-resolution values.

		Purpose:
			Preserve compatibility with saved media-resolution selections.

		Returns:
			List[str]: Supported media-resolution values.
		"""
		return [ 'media_resolution_high', 'media_resolution_medium',
			'media_resolution_low' ]

	def create_storage_client( self ) -> storage.Client:
		"""Create the Google Cloud Storage client.

		Purpose:
			Use Google Cloud credentials and the configured project for storage operations.

		Returns:
			storage.Client: Configured storage client.

		Raises:
			Error: Raised when client creation fails.
		"""
		try:
			self.client = storage.Client(
				project=self.project_id )
			return self.client
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'CloudBuckets'
			exception.method = 'create_storage_client( self ) -> storage.Client'
			Logger( ).write( exception )
			raise exception

	def create_bucket( self, bucket: str ) -> storage.Bucket:
		"""Create a bucket in the configured project..

		Purpose:
			Create a bucket in the configured project.

		Args:
			bucket (str): Bucket name without an object prefix.

		Returns:
			storage.Bucket: Requested bucket.

		Raises:
			Error: If validation or the provider operation fails.
		"""
		try:
			throw_if( 'bucket', bucket )
			if not re.fullmatch( r'[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]', bucket ) or any( not part or len( part ) > 63 for part in bucket.split( '.' ) ):
				raise ValueError( 'Invalid resource name for bucket.' )
			self.bucket_name = bucket
			self.client = self.create_storage_client( )
			self.bucket = self.client.create_bucket( self.bucket_name )
			return self.bucket
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'CloudBuckets'
			exception.method = 'create_bucket( self, bucket: str ) -> storage.Bucket'
			Logger( ).write( exception )
			raise exception

	def retrieve_bucket( self, bucket: str ) -> storage.Bucket:
		"""Read metadata for an existing bucket..

		Purpose:
			Read metadata for an existing bucket.

		Args:
			bucket (str): Bucket name without an object prefix.

		Returns:
			storage.Bucket: Requested bucket.

		Raises:
			Error: If validation or the provider operation fails.
		"""
		try:
			throw_if( 'bucket', bucket )
			if not re.fullmatch( r'[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]', bucket ) or any( not part or len( part ) > 63 for part in bucket.split( '.' ) ):
				raise ValueError( 'Invalid resource name for bucket.' )
			self.bucket_name = bucket
			self.client = self.create_storage_client( )
			self.bucket = self.client.get_bucket( self.bucket_name )
			return self.bucket
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'CloudBuckets'
			exception.method = 'retrieve_bucket( self, bucket: str ) -> storage.Bucket'
			Logger( ).write( exception )
			raise exception

	def delete_bucket( self, bucket: str ) -> bool:
		"""Delete an empty bucket without removing objects..

		Purpose:
			Delete an empty bucket without removing objects.

		Args:
			bucket (str): Bucket name without an object prefix.

		Returns:
			bool: True when deleted.

		Raises:
			Error: If validation or the provider operation fails.
		"""
		try:
			throw_if( 'bucket', bucket )
			if not re.fullmatch( r'[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]', bucket ) or any( not part or len( part ) > 63 for part in bucket.split( '.' ) ):
				raise ValueError( 'Invalid resource name for bucket.' )
			self.bucket_name = bucket
			self.client = self.create_storage_client( )
			self.bucket = self.client.bucket( self.bucket_name )
			self.bucket.delete( force=False )
			return True
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'CloudBuckets'
			exception.method = 'delete_bucket( self, bucket: str ) -> bool'
			Logger( ).write( exception )
			raise exception

	def list_buckets( self ) -> List[ str ]:
		"""List accessible bucket names.

		Purpose:
			List accessible bucket names. Keep named prefix selections separate from bucket operations.

		Returns:
			List[str]: Bucket names in the configured project.

		Raises:
			Error: If validation or the provider operation fails.
		"""
		try:
			self.client = self.create_storage_client( )
			return [ bucket.name for bucket in self.client.list_buckets( ) ]
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'CloudBuckets'
			exception.method = 'list_buckets( self ) -> List[ str ]'
			Logger( ).write( exception )
			raise exception
	def create( self, bucket: str, name: str ) -> Blob:
		"""Write an empty object, replacing existing content at the same name.

		Purpose:
			Create the requested resource and return its provider metadata.

		Args:
			bucket (str): Bucket name.
			name (str): Object name.

		Returns:
			Blob: Created object reference.

		Raises:
			Error: Raised when validation or object creation fails.
		"""
		try:
			throw_if( 'bucket', bucket )
			if not re.fullmatch( r'[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]', bucket ) or any( not part or len( part ) > 63 for part in bucket.split( '.' ) ):
				raise ValueError( 'Invalid resource name for bucket.' )
			throw_if( 'name', name )
			if name != name.strip( ):
				raise ValueError( 'name contains surrounding whitespace.' )
			self.bucket_name = bucket
			self.object_name = name
			self.client = self.create_storage_client( )
			self.bucket = self.client.bucket(
				self.bucket_name )
			self.blob = self.bucket.blob(
				self.object_name )
			self.blob.upload_from_string( b'' )
			self.response = self.blob
			return self.blob
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'CloudBuckets'
			exception.method = 'create( self, bucket: str, name: str ) -> Blob'
			Logger( ).write( exception )
			raise exception

	def upload( self, path: str, bucket: str, name: Optional[ str ]=None ) -> Blob:
		"""Upload a local file to a bucket.

		Purpose:
			Send a local file and return its provider resource for later use.

		Args:
			path (str): Local file path.
			bucket (str): Bucket name.
			name (Optional[str]): Optional object name. Defaults to ``None``.

		Returns:
			Blob: Uploaded object.

		Raises:
			Error: Raised when validation or upload fails.
		"""
		try:
			throw_if( 'path', path )
			if path != path.strip( ):
				raise ValueError( 'path contains surrounding whitespace.' )
			throw_if( 'bucket', bucket )
			if not re.fullmatch( r'[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]', bucket ) or any( not part or len( part ) > 63 for part in bucket.split( '.' ) ):
				raise ValueError( 'Invalid resource name for bucket.' )
			if name is not None and name != '':
				throw_if( 'name', name )
				if not isinstance( name, str ) or name != name.strip( ):
					raise ValueError( 'Invalid object name.' )
			self.file_path = path
			self.bucket_name = bucket
			self.object_name = (
				name if name else Path(
					self.file_path ).name)
			self.client = self.create_storage_client( )
			self.bucket = self.client.bucket(
				self.bucket_name )
			self.blob = self.bucket.blob(
				self.object_name )
			self.blob.upload_from_filename(
				self.file_path )
			self.response = self.blob
			return self.blob
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'CloudBuckets'
			exception.method = 'upload( self, path: str, bucket: str, name: Optional[ str ]=None ) -> Blob'
			Logger( ).write( exception )
			raise exception

	def retrieve( self, bucket: str, name: str ) -> Optional[ Blob ]:
		"""Retrieve object metadata.

		Purpose:
			Fetch metadata for the specified resource without changing its contents.

		Args:
			bucket (str): Bucket name.
			name (str): Object name.

		Returns:
			Optional[Blob]: Matching object, or None when absent.

		Raises:
			Error: Raised when validation or retrieval fails.
		"""
		try:
			throw_if( 'bucket', bucket )
			if not re.fullmatch( r'[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]', bucket ) or any( not part or len( part ) > 63 for part in bucket.split( '.' ) ):
				raise ValueError( 'Invalid resource name for bucket.' )
			throw_if( 'name', name )
			if name != name.strip( ):
				raise ValueError( 'name contains surrounding whitespace.' )
			self.bucket_name = bucket
			self.object_name = name
			self.client = self.create_storage_client( )
			self.bucket = self.client.bucket(
				self.bucket_name )
			self.response = self.bucket.get_blob(
				self.object_name )
			return self.response
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'CloudBuckets'
			exception.method = 'retrieve( self, bucket: str, name: str ) -> Optional[ Blob ]'
			Logger( ).write( exception )
			raise exception

	def list( self, bucket: str ) -> List[ Blob ]:
		"""List bucket objects.

		Purpose:
			Return all available resources using the SDK pagination iterator.

		Args:
			bucket (str): Bucket name.

		Returns:
			List[Blob]: Bucket objects.

		Raises:
			Error: Raised when validation or listing fails.
		"""
		try:
			throw_if( 'bucket', bucket )
			if not re.fullmatch( r'[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]', bucket ) or any( not part or len( part ) > 63 for part in bucket.split( '.' ) ):
				raise ValueError( 'Invalid resource name for bucket.' )
			self.bucket_name = bucket
			self.client = self.create_storage_client( )
			self.bucket = self.client.bucket(
				self.bucket_name )
			self.blobs = list(
				self.bucket.list_blobs( ) )
			self.listed_documents = {
				blob.name: blob.id
				for blob in self.blobs
			}
			self.response = self.blobs
			return self.blobs
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'CloudBuckets'
			exception.method = 'list( self, bucket: str ) -> List[ Blob ]'
			Logger( ).write( exception )
			raise exception

	def execute_grounded_interaction( self, prompt: str, model: str, tool_type: str, temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, frequency: Optional[ float ]=None, presence: Optional[ float ]=None, max_tokens: Optional[ int ]=None, stops: Optional[ List[ str ] ]=None, instruct: Optional[ str ]=None ) -> str:
		"""Execute a grounded Interactions request.

		Purpose:
			Use the selected Google tool to ground a stateless text request.

		Args:
			prompt (str): User prompt.
			model (str): Gemini model identifier.
			tool_type (str): Grounding tool type.
			temperature (Optional[float]): Sampling temperature from 0 to 2. Defaults to ``None``.
			top_p (Optional[float]): Top-P sampling value. Defaults to ``None``.
			frequency (Optional[float]): Compatibility frequency-penalty value. Defaults to ``None``.
			presence (Optional[float]): Compatibility presence-penalty value. Defaults to ``None``.
			max_tokens (Optional[int]): Nonnegative output-token limit. Zero omits the limit. Defaults to ``None``.
			stops (Optional[List[str]]): Nonempty literal stop strings, including whitespace. Defaults to ``None``.
			instruct (Optional[str]): Optional system instruction. Defaults to ``None``.

		Returns:
			str: Generated grounded response.

		Raises:
			Error: Raised when validation or execution fails.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'model', model )
			if model != model.strip( ):
				raise ValueError( 'model contains surrounding whitespace.' )
			throw_if( 'tool_type', tool_type )
			if tool_type != tool_type.strip( ):
				raise ValueError( 'tool_type contains surrounding whitespace.' )
			if tool_type not in (
					'google_search', 'google_maps' ):
				raise ValueError(
					f'Unsupported grounding tool: {tool_type}' )
			if temperature is not None and ( type( temperature ) not in ( int, float ) or not 0 <= temperature <= 2 ):
				raise ValueError( 'Temperature must be between 0 and 2.' )
			if top_p is not None and ( type( top_p ) not in ( int, float ) or not 0 <= top_p <= 1 ):
				raise ValueError( 'Top P must be between 0 and 1.' )
			if max_tokens is not None and ( type( max_tokens ) is not int or max_tokens < 0 ):
				raise ValueError( 'Expected a nonnegative integer token limit.' )
			if stops is not None and ( not isinstance( stops, list ) or any( not isinstance( item, str ) or not item for item in stops ) ):
				raise ValueError( 'Expected a list of nonempty stop strings.' )
			self.prompt = prompt
			if model not in self.model_options:
				raise ValueError( 'Unsupported model.' )
			self.model = model
			self.tool_type = tool_type
			if frequency is not None:
				throw_if( 'frequency', frequency )
				if type( frequency ) not in ( int, float ) or frequency != 0:
					raise ValueError( 'frequency must be zero.' )
			if presence is not None:
				throw_if( 'presence', presence )
				if type( presence ) not in ( int, float ) or presence != 0:
					raise ValueError( 'presence must be zero.' )
			self.temperature = temperature
			self.top_p = top_p
			self.frequency_penalty = frequency
			self.presence_penalty = presence
			self.max_tokens = max_tokens
			self.stops = stops.copy( ) if stops is not None else [ ]
			self.instructions = instruct

			self.generation_config = self.sampling_config( )
			throw_if( 'api_key', self.api_key )
			if self.api_key != self.api_key.strip( ):
				raise ValueError( 'api_key contains surrounding whitespace.' )
			self.genai_client = genai.Client( vertexai=False,
				api_key=self.api_key,
				http_options=types.HttpOptions(
					api_version='v1beta' ) )
			self.request = {
				'model': self.model,
				'input': self.prompt,
				'tools': [ { 'type': self.tool_type } ],
				'response_format': { 'type': 'text' },
				'store': False,
			}

			if self.instructions:
				self.request[ 'system_instruction' ] = self.instructions

			if self.generation_config:
				self.request[ 'generation_config' ] = self.generation_config

			self.interaction = self.genai_client.interactions.create(
				**self.request )
			self.response = self.interaction
			self.content_response = self.interaction
			output_text = ( self.interaction.output_text or '' ).strip( )
			throw_if( 'output_text', output_text )
			self.output_text = output_text
			return self.output_text
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'CloudBuckets'
			exception.method = 'execute_grounded_interaction( self, prompt: str, model: str, tool_type: str, temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, frequency: Optional[ float ]=None, presence: Optional[ float ]=None, max_tokens: Optional[ int ]=None, stops: Optional[ List[ str ] ]=None, instruct: Optional[ str ]=None ) -> str'
			Logger( ).write( exception )
			raise exception

	def web_search( self, prompt: str, model: str='gemini-3.5-flash-lite', temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, frequency: Optional[ float ]=None, presence: Optional[ float ]=None, max_tokens: Optional[ int ]=None, stops: Optional[ List[ str ] ]=None, instruct: Optional[ str ]=None ) -> str:
		"""Generate a Google Search-grounded response.

		Purpose:
			Use Google Search to ground the requested answer.

		Args:
			prompt (str): Question or instruction for the model.
			model (str): Gemini model identifier. Defaults to 'gemini-3.5-flash-lite'.
			temperature (Optional[float]): Optional sampling temperature. Defaults to None.
			top_p (Optional[float]): Optional nucleus sampling probability. Defaults to None.
			frequency (Optional[float]): Compatibility parameter. Use zero or omit. Defaults to None.
			presence (Optional[float]): Compatibility parameter. Use zero or omit. Defaults to None.
			max_tokens (Optional[int]): Output token limit. Zero uses the model default. Defaults to None.
			stops (Optional[List[str]]): Optional stop sequences. Defaults to None.
			instruct (Optional[str]): Optional system instructions. Defaults to None.

		Returns:
			str: Generated text for the supplied prompt.

		Raises:
			Error: If input validation or generation fails.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'model', model )
			if not isinstance( model, str ) or model != model.strip( ):
				raise ValueError( 'Invalid model identifier.' )
			if stops is not None and ( not isinstance( stops, list ) or any( not isinstance( item, str ) or not item for item in stops ) ):
				raise ValueError( 'Expected nonempty stop strings.' )
			if temperature is not None and ( type( temperature ) not in ( int, float ) or not 0 <= temperature <= 2 ):
				raise ValueError( 'Temperature must be between 0 and 2.' )
			if top_p is not None and ( type( top_p ) not in ( int, float ) or not 0 <= top_p <= 1 ):
				raise ValueError( 'Top P must be between 0 and 1.' )
			if max_tokens is not None and ( type( max_tokens ) is not int or max_tokens < 0 ):
				raise ValueError( 'Expected a nonnegative token limit.' )
			self.prompt = prompt
			if model not in self.model_options:
				raise ValueError( 'Unsupported model.' )
			self.model = model
			self.temperature = temperature
			self.top_p = top_p
			self.frequency_penalty = frequency
			self.presence_penalty = presence
			self.max_tokens = max_tokens
			self.stops = stops.copy( ) if stops is not None else [ ]
			self.instructions = instruct
			return self.execute_grounded_interaction(
				prompt=self.prompt,
				model=self.model,
				tool_type='google_search',
				temperature=self.temperature,
				top_p=self.top_p,
				frequency=self.frequency_penalty,
				presence=self.presence_penalty,
				max_tokens=self.max_tokens,
				stops=self.stops,
				instruct=self.instructions )
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'CloudBuckets'
			exception.method = "web_search( self, prompt: str, model: str='gemini-3.5-flash-lite', temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, frequency: Optional[ float ]=None, presence: Optional[ float ]=None, max_tokens: Optional[ int ]=None, stops: Optional[ List[ str ] ]=None, instruct: Optional[ str ]=None ) -> str"
			Logger( ).write( exception )
			raise exception

	def search_maps( self, prompt: str, model: str='gemini-3.5-flash-lite', temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, frequency: Optional[ float ]=None, presence: Optional[ float ]=None, max_tokens: Optional[ int ]=None, stops: Optional[ List[ str ] ]=None, instruct: Optional[ str ]=None ) -> str:
		"""Generate a Google Maps-grounded response.

		Purpose:
			Use Google Maps to ground the requested answer.

		Args:
			prompt (str): Question or instruction for the model.
			model (str): Gemini model identifier. Defaults to 'gemini-3.5-flash-lite'.
			temperature (Optional[float]): Optional sampling temperature. Defaults to None.
			top_p (Optional[float]): Optional nucleus sampling probability. Defaults to None.
			frequency (Optional[float]): Compatibility parameter. Use zero or omit. Defaults to None.
			presence (Optional[float]): Compatibility parameter. Use zero or omit. Defaults to None.
			max_tokens (Optional[int]): Output token limit. Zero uses the model default. Defaults to None.
			stops (Optional[List[str]]): Optional stop sequences. Defaults to None.
			instruct (Optional[str]): Optional system instructions. Defaults to None.

		Returns:
			str: Generated text for the supplied prompt.

		Raises:
			Error: If input validation or generation fails.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'model', model )
			if not isinstance( model, str ) or model != model.strip( ):
				raise ValueError( 'Invalid model identifier.' )
			if stops is not None and ( not isinstance( stops, list ) or any( not isinstance( item, str ) or not item for item in stops ) ):
				raise ValueError( 'Expected nonempty stop strings.' )
			if temperature is not None and ( type( temperature ) not in ( int, float ) or not 0 <= temperature <= 2 ):
				raise ValueError( 'Temperature must be between 0 and 2.' )
			if top_p is not None and ( type( top_p ) not in ( int, float ) or not 0 <= top_p <= 1 ):
				raise ValueError( 'Top P must be between 0 and 1.' )
			if max_tokens is not None and ( type( max_tokens ) is not int or max_tokens < 0 ):
				raise ValueError( 'Expected a nonnegative token limit.' )
			self.prompt = prompt
			if model not in self.model_options:
				raise ValueError( 'Unsupported model.' )
			self.model = model
			self.temperature = temperature
			self.top_p = top_p
			self.frequency_penalty = frequency
			self.presence_penalty = presence
			self.max_tokens = max_tokens
			self.stops = stops.copy( ) if stops is not None else [ ]
			self.instructions = instruct
			return self.execute_grounded_interaction(
				prompt=self.prompt,
				model=self.model,
				tool_type='google_maps',
				temperature=self.temperature,
				top_p=self.top_p,
				frequency=self.frequency_penalty,
				presence=self.presence_penalty,
				max_tokens=self.max_tokens,
				stops=self.stops,
				instruct=self.instructions )
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'CloudBuckets'
			exception.method = "search_maps( self, prompt: str, model: str='gemini-3.5-flash-lite', temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, frequency: Optional[ float ]=None, presence: Optional[ float ]=None, max_tokens: Optional[ int ]=None, stops: Optional[ List[ str ] ]=None, instruct: Optional[ str ]=None ) -> str"
			Logger( ).write( exception )
			raise exception

	def delete( self, bucket: str, name: str ) -> bool:
		"""Delete a bucket object.

		Purpose:
			Remove the specified resource using its provider identifier.

		Args:
			bucket (str): Bucket name.
			name (str): Object name.

		Returns:
			bool: True after successful deletion.

		Raises:
			Error: Raised when validation or deletion fails.
		"""
		try:
			throw_if( 'bucket', bucket )
			if not re.fullmatch( r'[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]', bucket ) or any( not part or len( part ) > 63 for part in bucket.split( '.' ) ):
				raise ValueError( 'Invalid resource name for bucket.' )
			throw_if( 'name', name )
			if name != name.strip( ):
				raise ValueError( 'name contains surrounding whitespace.' )
			self.bucket_name = bucket
			self.object_name = name
			self.client = self.create_storage_client( )
			self.bucket = self.client.bucket(
				self.bucket_name )
			self.blob = self.bucket.blob(
				self.object_name )
			self.blob.delete( )
			return True
		except Exception as e:
			if isinstance( e, Error ):
				raise
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'CloudBuckets'
			exception.method = 'delete( self, bucket: str, name: str ) -> bool'
			Logger( ).write( exception )
			raise exception

