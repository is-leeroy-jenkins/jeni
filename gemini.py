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
		ValueError: The argument is missing, blank, empty or outside the allowed dimension range.
		TypeError: The argument has an incompatible type.
	"""
	if value is None:
		raise ValueError( f'{name} is required.' )
	if isinstance( value, str ) and ( not value or ( name != 'stop sequence' and not value.strip( ) ) ):
		raise ValueError( f'{name} cannot be empty.' )
	if isinstance( value, (list, tuple, dict, set, bytes) ) and not value:
		raise ValueError( f'{name} cannot be empty.' )

	if name == 'dimensions':
		if type( value ) is not int or ( value != 0 and not 128 <= value <= 3072 ):
			raise ValueError( 'Dimensions must be 0 (default) or an integer from 128 to 3072.' )
		return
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
			exception.method = 'extract_text( self, interaction: Interaction ) -> Optional[ str ]'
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
		Supports individual text inputs and collections of independent text inputs, model-specific
		task instructions, configurable output dimensionality, and retrieval-document titles.

	Attributes:
		client (Optional[genai.Client]): Active Google Gen AI client.
		response (Optional[EmbedContentResponse]): Most recent embedding response.
		embedding (Optional[Union[List[float], List[List[float]]]]): Latest embedding result.
		embeddings (Optional[List[List[float]]]): Extracted embedding vectors.
		encoding_format (str): Numerical encoding format.
		dimensions (int): Output dimensionality, or zero for the model default.
		task_type (str): Selected embedding task.
		title (str): Optional retrieval-document title.
		embedding_config (Optional[EmbedContentConfig]): Provider embedding configuration.
		contents (Optional[Union[str, List[str], List[Content]]]): Provider input content.
		input_text (Optional[Union[str, List[str]]]): Original text supplied by the caller.
		config_values (Dict[str, Any]): Provider configuration arguments.
	"""
	client: Optional[ genai.Client ]
	response: Optional[ EmbedContentResponse ]
	embedding: Optional[ Union[ List[ float ], List[ List[ float ] ] ] ]
	embeddings: Optional[ List[ List[ float ] ] ]
	encoding_format: str
	dimensions: int
	task_type: str
	title: str
	embedding_config: Optional[ EmbedContentConfig ]
	contents: Optional[ Union[ str, List[ str ], List[ Content ] ] ]
	input_text: Optional[ Union[ str, List[ str ] ] ]
	config_values: Dict[ str, Any ]
	
	def __init__( self, model: str='gemini-embedding-2' ) -> None:
		"""Initialize the embeddings wrapper.

		Purpose:
			Initializes the embedding model, request configuration, input state,
			and response attributes.

		Args:
			model (str): Default embedding model. Defaults to 'gemini-embedding-2'.

		Returns:
			None: Initializes the instance attributes.
		"""
		super( ).__init__( )
		self.model = model
		self.client = None
		self.response = None
		self.embedding = None
		self.embeddings = None
		self.encoding_format = 'float'
		self.dimensions = 0
		self.task_type = ''
		self.title = ''
		self.embedding_config = None
		self.contents = None
		self.input_text = None
		self.config_values = { }
	
	@property
	def model_options( self ) -> List[ str ]:
		"""Return supported Gemini embedding models.

		Purpose:
			Provides the model identifiers supported by the embeddings wrapper.

		Returns:
			List[str]: Supported embedding model identifiers.
		"""
		return [ 'gemini-embedding-2', 'gemini-embedding-001', ]
	
	@property
	def encoding_options( self ) -> List[ str ]:
		"""Return supported embedding encodings.

		Purpose:
			Provides the numerical encoding supported by the Gemini embeddings API.

		Returns:
			List[str]: Supported embedding encoding formats.
		"""
		return [ 'float', ]
	
	@property
	def task_options( self ) -> List[ str ]:
		"""Return supported embedding tasks.

		Purpose:
			Provides task selections submitted through the native task_type parameter
			for Gemini Embedding 001 or incorporated into text instructions for
			Gemini Embedding 2.

		Returns:
			List[str]: Supported embedding task identifiers, including an empty
				string when no task is specified.
		"""
		return [ '', 'RETRIEVAL_QUERY', 'RETRIEVAL_DOCUMENT', 'SEMANTIC_SIMILARITY',
			'CLASSIFICATION', 'CLUSTERING', 'QUESTION_ANSWERING', 'FACT_VERIFICATION',
			'CODE_RETRIEVAL_QUERY', ]
	
	def normalize_dimensions( self, dimensions: int = 0 ) -> Optional[ int ]:
		"""Return the provider output dimensionality.

		Purpose:
			Preserves the requested dimensionality and represents the model-default
			selection as an omitted provider parameter.

		Args:
			dimensions (int): Requested output dimensionality. Zero selects the model
				default. Positive values must be between 128 and 3072.

		Returns:
			Optional[int]: Requested output dimensionality, or None for the model default.

		Raises:
			Error: Raised when the supplied dimensionality is invalid.
		"""
		try:
			throw_if( 'dimensions', dimensions )
			self.dimensions = dimensions
			return self.dimensions or None
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Embeddings'
			exception.method = 'normalize_dimensions( self, dimensions: int=0 ) -> Optional[ int ]'
			Logger( ).write( exception )
			raise exception
	
	def normalize_contents( self, text: Union[ str, List[ str ] ] ) -> Union[ str, List[ str ] ]:
		"""Return validated embedding input.

		Purpose:
			Preserves the original text and its input structure without modifying
			whitespace, converting values, or removing collection elements.

		Args:
			text (Union[str, List[str]]): Nonempty text or a nonempty list of
				nonempty strings.

		Returns:
			Union[str, List[str]]: Original validated text input.

		Raises:
			Error: Raised when the supplied text is invalid.
		"""
		try:
			throw_if( 'text', text )
			self.input_text = text
			self.contents = self.input_text
			return self.input_text
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Embeddings'
			exception.method = 'normalize_contents( self, **args ) -> Union[ str, List[ str ] ]'
			Logger( ).write( exception )
			raise exception
	
	def build_embedding_config( self, model: str, dimensions: int=0, task_type: str='',
		title: str='' ) -> EmbedContentConfig:
		"""Build the embedding request configuration.

		Purpose:
			Constructs the output-dimensionality configuration for both supported
			models. Includes native task and retrieval-document title parameters
			only when using Gemini Embedding 001.

		Args:
			model (str): Supported Gemini embedding model identifier.
			dimensions (int): Output dimensionality between 128 and 3072.
				Defaults to zero for the model default.
			task_type (str): Supported embedding task. Defaults to an empty string.
			title (str): Optional retrieval-document title. Defaults to an empty string.

		Returns:
			EmbedContentConfig: Provider embedding configuration.

		Raises:
			Error: Raised when an argument or configuration is invalid.
		"""
		try:
			throw_if( 'model', model )
			self.model = model
			self.dimensions = dimensions
			self.task_type = task_type
			self.title = title
			if self.model not in self.model_options:
				raise ValueError( f'Unsupported embedding model: {self.model}' )
			if self.task_type not in self.task_options:
				raise ValueError( f'Unsupported embedding task: {self.task_type}' )
			if self.dimensions != 0 or type( self.dimensions ) is not int:
				throw_if( 'dimensions', self.dimensions )
			if not isinstance( self.title, str ):
				raise TypeError( 'title must be a string.' )
			if self.title and self.task_type != 'RETRIEVAL_DOCUMENT':
				raise ValueError( 'A title requires the RETRIEVAL_DOCUMENT task.' )
			self.config_values = { }
			if self.dimensions:
				self.config_values[ 'output_dimensionality' ] = self.dimensions
			if self.model == 'gemini-embedding-001':
				if self.task_type:
					self.config_values[ 'task_type' ] = self.task_type
				if self.title:
					self.config_values[ 'title' ] = self.title
			self.embedding_config = EmbedContentConfig( **self.config_values )
			return self.embedding_config
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Embeddings'
			exception.method = 'build_embedding_config( self, **args ) -> EmbedContentConfig'
			Logger( ).write( exception )
			raise exception
	
	def extract_embeddings( self ) -> Union[ List[ float ], List[ List[ float ] ] ]:
		"""Extract vectors from the embedding response.

		Purpose:
			Extracts numerical vectors from the provider response while preserving
			the correspondence between the original inputs and returned embeddings.

		Returns:
			Union[List[float], List[List[float]]]: A single vector for a string input
				or a list of vectors for a list input.

		Raises:
			Error: Raised when the response is empty, the number of embeddings does
				not match the number of inputs, or a vector has invalid dimensions
				or nonfinite coordinates.
		"""
		try:
			if self.response is None or not self.response.embeddings:
				raise ValueError( 'Gemini returned no embeddings.' )
			expected = len( self.input_text ) if isinstance( self.input_text, list ) else 1
			dimensions = self.dimensions or 3072
			if len( self.response.embeddings ) != expected:
				raise ValueError( 'Gemini must return one embedding per input.' )
			vectors = [ ]
			for item in self.response.embeddings:
				if not item.values or len( item.values ) != dimensions:
					raise ValueError( 'Unexpected embedding dimensionality.' )
				if not all( math.isfinite( value ) for value in item.values ):
					raise ValueError( 'An embedding contains nonfinite coordinates.' )
				vectors.append( item.values )
			self.embeddings = vectors
			self.embedding = self.embeddings if isinstance( self.input_text, list ) else \
			self.embeddings[ 0 ]
			return self.embedding
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Embeddings'
			exception.method = 'extract_embeddings( self ) -> Union[ List[ float ], List[ List[ float ] ] ]'
			Logger( ).write( exception )
			raise exception
	
	def create( self, text: Union[ str, List[ str ] ], model: str='gemini-embedding-2',
		dimensions: int=0, task_type: str='', title: str='',
		encoding_format: str='float' ) -> Union[ List[ float ], List[ List[ float ] ] ]:
		"""Create text embeddings.

		Purpose:
			Submits text to the selected Gemini embedding model and returns the
			resulting numerical vectors. Preserves independent input documents
			and applies the task configuration appropriate to the selected model.

		Args:
			text (Union[str, List[str]]): Nonempty text or a nonempty list of
				nonempty strings.
			model (str): Supported Gemini embedding model identifier.
				Defaults to 'gemini-embedding-2'.
			dimensions (int): Requested output dimensionality between 128 and 3072.
				Defaults to zero for the model default.
			task_type (str): Supported embedding task. Defaults to an empty string.
			title (str): Optional retrieval-document title. Defaults to an empty string.
			encoding_format (str): Numerical encoding format. Defaults to 'float',
				the only encoding supported by this wrapper.

		Returns:
			Union[List[float], List[List[float]]]: A single embedding vector for a
				string input or one embedding vector per element of a list input,
				preserving the original input order.

		Raises:
			Error: Raised when argument validation, request construction,
				provider execution, or response extraction fails.
		"""
		try:
			self.response = None
			self.embedding = None
			self.embeddings = None
			throw_if( 'text', text )
			self.input_text = text
			self.contents = self.input_text
			self.model = model
			self.dimensions = dimensions
			self.task_type = task_type
			self.title = title
			self.encoding_format = encoding_format
			if self.encoding_format not in self.encoding_options:
				raise ValueError( 'The Gemini embeddings API supports float encoding only.' )
			self.embedding_config = self.build_embedding_config( model=self.model,
				dimensions=self.dimensions, task_type=self.task_type, title=self.title )
			if self.model == 'gemini-embedding-2':
				tasks = { 'RETRIEVAL_QUERY': 'search result',
					'QUESTION_ANSWERING': 'question answering',
					'FACT_VERIFICATION': 'fact checking', 'CODE_RETRIEVAL_QUERY': 'code retrieval',
					'CLASSIFICATION': 'classification', 'CLUSTERING': 'clustering',
					'SEMANTIC_SIMILARITY': 'sentence similarity', }
				chunks = self.input_text if isinstance( self.input_text, list ) else [
					self.input_text ]
				self.contents = [ ]
				for chunk in chunks:
					if self.task_type == 'RETRIEVAL_DOCUMENT':
						chunk = f"title: {self.title or 'none'} | text: {chunk}"
					
					elif self.task_type:
						chunk = f'task: {tasks[ self.task_type ]} | query: {chunk}'
					self.contents.append( Content( parts=[ Part( text=chunk ) ] ) )
			self.client = genai.Client( vertexai=False, api_key=self.api_key )
			self.response = self.client.models.embed_content( model=self.model,
				contents=self.contents, config=self.embedding_config )
			return self.extract_embeddings( )
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Embeddings'
			exception.method = 'create( self, **args ) -> Union[ List[ float ], List[ List[ float ] ] ]'
			Logger( ).write( exception )
			raise exception

class TTS( Gemini ):
	"""Gemini text-to-speech wrapper.

	Purpose:
		Converts text into single-speaker audio through the Gemini Interactions API.
		Applies speech-delivery instructions through speech metadata, configures the
		selected voice, extracts generated audio, and returns WAV bytes or writes
		the audio to a local file.

	Attributes:
		client (Optional[genai.Client]): Active Gemini SDK client.
		http_options (HttpOptions): Gemini client HTTP configuration.
		speed (Optional[float]): Relative speech-delivery speed.
		voice (str): Selected prebuilt Gemini voice.
		response (Optional[interactions.Interaction]): Most recent provider response.
		interaction (Optional[interactions.Interaction]): Most recent Gemini Interaction.
		audio_path (Optional[str]): Optional output WAV path.
		response_format (str): Application-facing audio format.
		input_text (Optional[str]): Verbatim text submitted for speech synthesis.
		input_content (List[Dict[str, Any]]): Structured speech-generation input.
		audio_bytes (Optional[bytes]): Generated WAV audio.
		pcm_bytes (Optional[bytes]): Raw PCM audio returned by Gemini.
		generation_config (Dict[str, Any]): Speech-generation configuration.
		audio_config (Dict[str, Any]): Provider audio-response configuration.
		channel_count (int): Number of audio channels.
		pcm_data (Optional[bytes]): PCM samples used for WAV encoding.
		sample_rate (int): Audio samples per second.
		sample_width (int): Number of bytes per audio sample.
		text (Optional[str]): Original text supplied for synthesis.
		speech_style (str): Speech-delivery instructions.
	"""

	client: Optional[ genai.Client ]
	http_options: HttpOptions
	speed: Optional[ float ]
	voice: str
	response: Optional[ interactions.Interaction ]
	interaction: Optional[ interactions.Interaction ]
	audio_path: Optional[ str ]
	response_format: str
	input_text: Optional[ str ]
	input_content: List[ Dict[ str, Any ] ]
	audio_bytes: Optional[ bytes ]
	pcm_bytes: Optional[ bytes ]
	generation_config: Dict[ str, Any ]
	audio_config: Dict[ str, Any ]
	channel_count: int
	pcm_data: Optional[ bytes ]
	sample_rate: int
	sample_width: int
	text: Optional[ str ]
	speech_style: str

	def __init__( self, model: str='gemini-3.8-flash-tts' ) -> None:
		"""Initialize the TTS wrapper.

		Purpose:
			Initializes the model, speech settings, audio configuration,
			request attributes, and response state.

		Args:
			model (str): Default Gemini text-to-speech model.
				Defaults to 'gemini-3.8-flash-tts'.

		Returns:
			None: Initializes the instance attributes.
		"""
		super( ).__init__( )
		self.model = model
		self.api_version = 'v1beta'
		self.http_options = types.HttpOptions( api_version=self.api_version )
		self.client = None
		self.number = 1
		self.temperature = None
		self.top_p = None
		self.frequency_penalty = 0.0
		self.presence_penalty = 0.0
		self.max_tokens = 0
		self.instructions = ''
		self.voice = 'Kore'
		self.speed = 1.0
		self.response = None
		self.interaction = None
		self.response_format = 'audio/wav'
		self.audio_path = None
		self.input_text = None
		self.input_content = [ ]
		self.audio_bytes = None
		self.pcm_bytes = None
		self.generation_config = { }
		self.audio_config = { }
		self.response_modalities = [ 'audio', ]
		self.channel_count = 1
		self.pcm_data = None
		self.sample_rate = 24000
		self.sample_width = 2
		self.text = None
		self.speech_style = ''

	@property
	def model_options( self ) -> List[ str ]:
		"""Return supported Gemini text-to-speech models.

		Purpose:
			Provides the Gemini speech-generation model identifiers
			exposed by the Jeni Audio mode.

		Returns:
			List[str]: Supported Gemini text-to-speech models.
		"""
		return [ 'gemini-3.8-flash-tts', 'gemini-3.8-flash-lite-tts', ]

	@property
	def format_options( self ) -> List[ str ]:
		"""Return supported audio formats.

		Purpose:
			Provides the WAV output format supported by the wrapper.

		Returns:
			List[str]: Supported application audio formats.
		"""
		return [ 'audio/wav', ]

	@property
	def voice_options( self ) -> List[ str ]:
		"""Return supported prebuilt Gemini voices.

		Purpose:
			Provides the prebuilt single-speaker voices exposed
			by the Jeni Audio controls.

		Returns:
			List[str]: Supported Gemini voice identifiers.
		"""
		return [ 'Achernar', 'Achird', 'Algenib', 'Algieba', 'Alnilam',
			'Aoede', 'Autonoe', 'Callirrhoe', 'Charon', 'Despina',
			'Enceladus', 'Erinome', 'Fenrir', 'Gacrux', 'Iapetus',
			'Kore', 'Laomedeia', 'Leda', 'Orus', 'Puck',
			'Pulcherrima', 'Rasalgethi', 'Sadachbia', 'Sadaltager',
			'Schedar', 'Sulafat', 'Umbriel', 'Vindemiatrix',
			'Zephyr', 'Zubenelgenubi', ]

	def to_wave_bytes( self, pcm_data: bytes, rate: int=24000, channels: int=1,
		sample_width: int=2 ) -> bytes:
		"""Wrap PCM audio in a WAV container.

		Purpose:
			Encodes raw PCM samples into an in-memory WAV file using
			the supplied sample rate, channel count, and sample width.

		Args:
			pcm_data (bytes): Nonempty raw PCM audio containing complete frames.
			rate (int): Positive sample rate in hertz. Defaults to 24000.
			channels (int): Positive audio channel count. Defaults to 1.
			sample_width (int): Bytes per sample, from 1 to 4. Defaults to 2.

		Returns:
			bytes: Complete WAV audio file.

		Raises:
			Error: Raised when an argument is invalid or WAV encoding fails.
		"""
		try:
			throw_if( 'pcm_data', pcm_data )
			if type( rate ) is not int or rate < 1:
				raise ValueError( 'rate must be a positive integer.' )

			if type( channels ) is not int or channels < 1:
				raise ValueError( 'channels must be a positive integer.' )

			if type( sample_width ) is not int or not 1 <= sample_width <= 4:
				raise ValueError( 'sample_width must be an integer from 1 to 4.' )

			self.pcm_data = pcm_data
			self.sample_rate = rate
			self.channel_count = channels
			self.sample_width = sample_width
			if len( self.pcm_data ) % ( self.channel_count * self.sample_width ):
				raise ValueError( 'PCM audio contains an incomplete frame.' )

			with io.BytesIO( ) as buffer:
				with wave.open( buffer, 'wb' ) as wave_file:
					wave_file.setnchannels( self.channel_count )
					wave_file.setsampwidth( self.sample_width )
					wave_file.setframerate( self.sample_rate )
					wave_file.writeframes( self.pcm_data )

				return buffer.getvalue( )
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'TTS'
			exception.method = 'to_wave_bytes( self, **args ) -> bytes'
			Logger( ).write( exception )
			raise exception

	def normalize_voice( self, voice: Optional[ str ]='Kore' ) -> str:
		"""Select a supported Gemini voice.

		Purpose:
			Preserves supported voice identifiers and selects Kore when
			the caller does not specify a voice.

		Args:
			voice (Optional[str]): Supported prebuilt voice identifier.
				Defaults to 'Kore'. None also selects Kore.

		Returns:
			str: Selected Gemini voice identifier.

		Raises:
			Error: Raised when the supplied voice is unsupported.
		"""
		try:
			self.voice = 'Kore' if voice is None else voice
			if self.voice not in self.voice_options:
				raise ValueError( f'Unsupported Gemini voice: {self.voice}' )

			return self.voice
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'TTS'
			exception.method = 'normalize_voice( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception

	def build_speech_input( self ) -> List[ Dict[ str, Any ] ]:
		"""Build structured speech-generation input.

		Purpose:
			Separates the verbatim transcript from speech-delivery instructions.
			Encodes performance and pacing instructions through the Gemini
			speech_metadata annotation.

		Returns:
			List[Dict[str, Any]]: Structured Gemini speech-generation input.

		Raises:
			Error: Raised when speech settings or input construction are invalid.
		"""
		try:
			if self.instructions is not None and not isinstance( self.instructions, str ):
				raise TypeError( 'Speech instructions must be a string.' )

			if self.speed is not None and ( type( self.speed ) not in ( int, float )
				or not math.isfinite( self.speed ) or self.speed < 0 ):
				raise ValueError( 'Speech speed must be a finite nonnegative number.' )

			style_parts: List[ str ] = [ ]
			if self.instructions:
				style_parts.append( self.instructions )

			if self.speed is not None:
				if self.speed < 0.9:
					style_parts.append( 'Speak slowly and clearly.' )

				elif self.speed > 1.1:
					style_parts.append( 'Speak at a faster, energetic pace.' )

			self.speech_style = '\n\n'.join( style_parts )
			self.input_text = self.text
			content = { 'type': 'text', 'text': self.input_text, }
			if self.speech_style:
				content[ 'annotations' ] = [
					{ 'type': 'speech_metadata', 'style': self.speech_style, }, ]

			self.input_content = [
				{ 'type': 'user_input', 'content': [ content, ], }, ]

			return self.input_content
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'TTS'
			exception.method = 'build_speech_input( self ) -> List[ Dict[ str, Any ] ]'
			Logger( ).write( exception )
			raise exception

	def normalize_tts_prompt( self, text: str, speed: Optional[ float ]=1.0,
		instruct: Optional[ str ]='' ) -> str:
		"""Prepare the speech-generation transcript.

		Purpose:
			Preserves the original text and constructs separate speech-delivery
			metadata. Retains the existing public method contract for callers
			that prepare speech-generation input directly.

		Args:
			text (str): Nonempty text to synthesize.
			speed (Optional[float]): Nonnegative relative speech-delivery speed.
				Defaults to 1.0. None omits pacing instructions.
			instruct (Optional[str]): Speech-performance instructions.
				Defaults to an empty string.

		Returns:
			str: Original text supplied for speech synthesis.

		Raises:
			Error: Raised when an argument or speech configuration is invalid.
		"""
		try:
			throw_if( 'speech text', text )
			self.text = text
			self.speed = speed
			self.instructions = instruct
			self.input_content = self.build_speech_input( )
			return self.input_text
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'TTS'
			exception.method = 'normalize_tts_prompt( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception

	def build_generation_config( self, voice: str, temperature: Optional[ float ]=None,
		top_p: Optional[ float ]=None, max_tokens: Optional[ int ]=0 ) -> Dict[ str, Any ]:
		"""Build the speech-generation configuration.

		Purpose:
			Constructs the single-speaker configuration and includes
			explicitly supplied inference parameters.

		Args:
			voice (str): Supported prebuilt Gemini voice.
			temperature (Optional[float]): Sampling temperature from 0 to 2.
				Defaults to None, which uses the provider default.
			top_p (Optional[float]): Top-p sampling value from 0 to 1.
				Defaults to None, which uses the provider default.
			max_tokens (Optional[int]): Nonnegative output-token limit.
				Defaults to zero. Zero or None omits the provider parameter.

		Returns:
			Dict[str, Any]: Gemini Interactions generation configuration.

		Raises:
			Error: Raised when a voice or inference parameter is invalid.
		"""
		try:
			throw_if( 'voice', voice )
			self.voice = voice
			self.temperature = temperature
			self.top_p = top_p
			self.max_tokens = max_tokens
			if self.voice not in self.voice_options:
				raise ValueError( f'Unsupported Gemini voice: {self.voice}' )

			self.generation_config = self.sampling_config( )
			self.generation_config[ 'speech_config' ] = [
				{ 'voice': self.voice, }, ]

			return self.generation_config
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'TTS'
			exception.method = 'build_generation_config( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception

	def create_speech( self, text: str, filepath: Optional[ str ]=None,
		model: str='gemini-3.8-flash-tts', format: str='audio/wav',
		speed: Optional[ float ]=1.0, voice: Optional[ str ]='Kore',
		frequency: Optional[ float ]=0.0, presense: Optional[ float ]=0.0,
		max_tokens: Optional[ int ]=0, instruct: Optional[ str ]='',
		temperature: Optional[ float ]=None,
		top_p: Optional[ float ]=None ) -> Union[ bytes, str ]:
		"""Generate speech through the Gemini Interactions API.

		Purpose:
			Builds structured speech input and generation configuration,
			submits the request to Gemini, extracts the generated audio,
			and returns WAV bytes or writes the audio to a local file.

		Args:
			text (str): Nonempty text to synthesize.
			filepath (Optional[str]): Output WAV path. Defaults to None,
				which returns the generated audio bytes.
			model (str): Supported Gemini speech-generation model.
				Defaults to 'gemini-3.8-flash-tts'.
			format (str): Output audio MIME type. Defaults to 'audio/wav'.
			speed (Optional[float]): Nonnegative relative speech-delivery speed.
				Defaults to 1.0. None omits pacing instructions.
			voice (Optional[str]): Supported Gemini voice.
				Defaults to 'Kore'. None also selects Kore.
			frequency (Optional[float]): Compatibility frequency penalty.
				Must be zero or None. Defaults to 0.0.
			presense (Optional[float]): Compatibility presence penalty.
				Must be zero or None. Defaults to 0.0.
			max_tokens (Optional[int]): Nonnegative output-token limit.
				Defaults to zero. Zero or None omits the provider parameter.
			instruct (Optional[str]): Speech-performance instructions.
				Defaults to an empty string.
			temperature (Optional[float]): Sampling temperature from 0 to 2.
				Defaults to None, which uses the provider default.
			top_p (Optional[float]): Top-p sampling value from 0 to 1.
				Defaults to None, which uses the provider default.

		Returns:
			Union[bytes, str]: Generated WAV bytes when filepath is None,
				or the path of the written WAV file.

		Raises:
			Error: Raised when validation, request execution, audio
				extraction, WAV encoding, or file writing fails.
		"""
		try:
			throw_if( 'speech text', text )
			self.response = None
			self.interaction = None
			self.content_response = None
			self.audio_bytes = None
			self.pcm_bytes = None
			self.pcm_data = None
			self.text = text
			self.audio_path = filepath
			self.model = model
			self.response_format = format
			self.speed = speed
			self.voice = 'Kore' if voice is None else voice
			self.frequency_penalty = frequency
			self.presence_penalty = presense
			self.max_tokens = max_tokens
			self.instructions = instruct
			self.temperature = temperature
			self.top_p = top_p
			self.sample_rate = 24000
			self.channel_count = 1
			self.sample_width = 2
			if self.model not in self.model_options:
				raise ValueError( f'Unsupported Gemini TTS model: {self.model}' )

			if self.response_format not in self.format_options:
				raise ValueError( 'Gemini TTS supports WAV output only.' )

			if self.audio_path is not None:
				if not isinstance( self.audio_path, str ) or not self.audio_path.strip( ):
					raise ValueError( 'filepath must be a nonempty string.' )

			if self.frequency_penalty is not None and (
				type( self.frequency_penalty ) not in ( int, float )
				or self.frequency_penalty != 0 ):
				raise ValueError( 'frequency must be zero or None.' )

			if self.presence_penalty is not None and (
				type( self.presence_penalty ) not in ( int, float )
				or self.presence_penalty != 0 ):
				raise ValueError( 'presense must be zero or None.' )

			self.input_content = self.build_speech_input( )
			self.generation_config = self.build_generation_config( voice=self.voice,
				temperature=self.temperature, top_p=self.top_p, max_tokens=self.max_tokens )

			self.audio_config = { 'type': 'audio',
				'mime_type': self.response_format, 'sample_rate': self.sample_rate, }

			self.client = genai.Client( vertexai=False, api_key=self.api_key,
				http_options=self.http_options )

			self.interaction = self.client.interactions.create( model=self.model,
				input=self.input_content, response_format=self.audio_config,
				generation_config=self.generation_config, store=False )

			self.response = self.interaction
			self.content_response = self.interaction
			output_audio = self.interaction.output_audio
			if output_audio is None or not output_audio.data:
				raise ValueError( 'Gemini returned no audio content.' )

			decoded_audio = base64.b64decode( output_audio.data, validate=True )
			if decoded_audio.startswith( b'RIFF' ) and decoded_audio[ 8:12 ] == b'WAVE':
				with wave.open( io.BytesIO( decoded_audio ), 'rb' ) as audio:
					frame_count = audio.getnframes( )
					self.channel_count = audio.getnchannels( )
					self.sample_rate = audio.getframerate( )
					self.sample_width = audio.getsampwidth( )
					if frame_count < 1:
						raise ValueError( 'Gemini returned an empty WAV response.' )

					expected_size = frame_count * self.channel_count * self.sample_width

					if len( audio.readframes( frame_count ) ) != expected_size:
						raise ValueError( 'Gemini returned an incomplete WAV response.' )

				self.audio_bytes = decoded_audio
			
			elif ( output_audio.mime_type or '' ).lower( ).split( ';' )[ 0 ] == 'audio/l16':
				self.pcm_bytes = decoded_audio
				self.audio_bytes = self.to_wave_bytes( pcm_data=self.pcm_bytes,
					rate=self.sample_rate, channels=self.channel_count,
					sample_width=self.sample_width )

			else:
				raise ValueError( 'Expected WAV or linear PCM audio.' )
			if self.audio_path is not None:
				with open( self.audio_path, 'wb' ) as audio_file:
					audio_file.write( self.audio_bytes )

				return self.audio_path

			return self.audio_bytes
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'TTS'
			exception.method = 'create_speech( self, **args ) -> Union[ bytes, str ]'
			Logger( ).write( exception )
			raise exception



class Transcription( Gemini ):
	"""Gemini audio-transcription wrapper.

	Purpose:
		Transcribes local audio files through the Gemini Interactions API.
		Resolves audio MIME types, constructs transcription prompts, configures
		inference parameters, and executes multimodal audio requests through
		the shared audio-interaction function.

	Attributes:
		client (Optional[genai.Client]): Active Gemini SDK client.
		http_options (HttpOptions): Gemini client HTTP configuration.
		transcript (Optional[str]): Generated transcription text.
		file_path (Optional[str]): Local source audio-file path.
		mime_type (Optional[str]): Source audio MIME type.
		uploaded_file (Optional[File]): Most recently uploaded Gemini file.
		interaction (Optional[interactions.Interaction]): Latest Gemini Interaction.
		response (Optional[interactions.Interaction]): Latest provider response.
		generation_config (Dict[str, Any]): Interactions generation configuration.
		end_time (float): Transcription ending timestamp in seconds.
		file_uri (Optional[str]): URI assigned to the uploaded audio file.
		language (Optional[str]): Spoken-language hint.
		request (Dict[str, Any]): Gemini Interactions request configuration.
		start_time (float): Transcription starting timestamp in seconds.
		uploaded_mime_type (Optional[str]): MIME type of the uploaded audio.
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

	def __init__( self, n: int=1, model: str='gemini-3.6-flash', temperature: float=0.8, top_p: float=0.9, frequency: float=0.0, presence: float=0.0, max_tokens: int=10000, instruct: Optional[ str ]='' ) -> None:
		"""Initialize the transcription wrapper.

		Purpose:
			Initializes transcription settings, inference parameters, audio-file
			attributes, request configuration, and response state.

		Args:
			n (int): Candidate-count compatibility parameter. Defaults to 1.
			model (str): Gemini audio-understanding model.
				Defaults to 'gemini-3.6-flash'.
			temperature (float): Sampling temperature from 0 to 2.
				Defaults to 0.8.
			top_p (float): Top-p sampling value from 0 to 1.
				Defaults to 0.9.
			frequency (float): Frequency penalty compatibility parameter.
				Defaults to 0.0. Not submitted to the provider.
			presence (float): Presence penalty compatibility parameter.
				Defaults to 0.0. Not submitted to the provider.
			max_tokens (int): Nonnegative output-token limit.
				Defaults to 10000. Zero omits the provider parameter.
			instruct (Optional[str]): System instructions.
				Defaults to an empty string.

		Returns:
			None: Initializes the instance attributes.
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
		self.language = ''
		self.request = { }
		self.start_time = 0.0
		self.uploaded_mime_type = None

	@property
	def model_options( self ) -> List[ str ]:
		"""Return configured transcription models.

		Purpose:
			Provides the Gemini audio-understanding model identifiers
			exposed by the Jeni Audio mode.

		Returns:
			List[str]: Available transcription model identifiers.
		"""
		return [ 'gemini-3.6-flash', 'gemini-3.1-pro-preview',
			'gemini-3.5-flash-lite', 'gemini-3.8-flash', ]

	@property
	def language_options( self ) -> List[ str ]:
		"""Return transcription language options.

		Purpose:
			Provides spoken-language hints and automatic language
			detection options exposed by the Jeni Audio mode.

		Returns:
			List[str]: Available spoken-language selections.
		"""
		return [ '', 'Auto Detect', 'English', 'Spanish', 'French',
			'German', 'Italian', 'Portuguese', 'Dutch', 'Russian',
			'Ukrainian', 'Polish', 'Arabic', 'Hebrew', 'Hindi',
			'Bengali', 'Urdu', 'Chinese', 'Japanese', 'Korean',
			'Vietnamese', 'Thai', 'Indonesian', 'Filipino', ]

	@property
	def mime_options( self ) -> List[ str ]:
		"""Return configured audio MIME types.

		Purpose:
			Provides the audio MIME-type selections exposed by
			the Jeni Audio mode.

		Returns:
			List[str]: Available audio MIME types.
		"""
		return [ 'audio/wav', 'audio/mpeg', 'audio/mp3',
			'audio/mp4', 'audio/x-m4a', 'audio/aac',
			'audio/ogg', 'audio/flac', 'audio/webm', ]

	def normalize_mime_type( self, path: str, mime_type: Optional[ str ]='' ) -> str:
		"""Resolve the source audio MIME type.

		Purpose:
			Validates the source path and preserves an explicitly supplied
			MIME type. Determines the MIME type from the file extension
			when an explicit MIME type is not supplied.

		Args:
			path (str): Nonempty local audio-file path.
			mime_type (Optional[str]): Explicit audio MIME type.
				Defaults to an empty string. None or an empty string
				enables extension-based MIME-type detection.

		Returns:
			str: Source audio MIME type.

		Raises:
			Error: Raised when the path or MIME type is invalid.
		"""
		try:
			throw_if( 'path', path )
			self.file_path = path
			self.mime_type = mime_type

			# Automatic MIME-Type Detection
			if self.mime_type is None or self.mime_type == '':
				mime_types = { '.wav': 'audio/wav',
					'.mp3': 'audio/mpeg',
					'.mpeg': 'audio/mpeg',
					'.mp4': 'audio/mp4',
					'.m4a': 'audio/mp4',
					'.aac': 'audio/aac',
					'.ogg': 'audio/ogg',
					'.oga': 'audio/ogg',
					'.flac': 'audio/flac',
					'.webm': 'audio/webm', }

				self.mime_type = mime_types.get(
					Path( self.file_path ).suffix.lower( ) )

			if self.mime_type not in self.mime_options:
				raise ValueError( f'Unsupported audio MIME type: {self.mime_type}' )

			return self.mime_type
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Transcription'
			exception.method = 'normalize_mime_type( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception

	def build_prompt( self, language: Optional[ str ]='', start_time: float=0.0, end_time: float=0.0 ) -> str:
		"""Build the transcription prompt.

		Purpose:
			Constructs transcription instructions with optional spoken-language
			and time-range constraints. Time constraints are communicated through
			the prompt without modifying the source audio.

		Args:
			language (Optional[str]): Spoken-language hint.
				Defaults to an empty string. None, an empty string,
				or 'Auto Detect' omits the language instruction.
			start_time (float): Nonnegative starting timestamp in seconds.
				Defaults to zero.
			end_time (float): Nonnegative ending timestamp in seconds.
				Defaults to zero, which omits the ending constraint.
				A positive value must exceed start_time.

		Returns:
			str: Complete transcription prompt.

		Raises:
			Error: Raised when a language hint or timestamp is invalid.
		"""
		try:
			if language is not None and not isinstance( language, str ):
				raise TypeError( 'language must be a string.' )

			if type( start_time ) not in ( int, float ) or not math.isfinite( start_time ) or start_time < 0:
				raise ValueError( 'start_time must be a finite nonnegative number.' )

			if type( end_time ) not in ( int, float ) or not math.isfinite( end_time ) or end_time < 0:
				raise ValueError( 'end_time must be a finite nonnegative number.' )

			if end_time and end_time <= start_time:
				raise ValueError( 'Audio end time must follow start time.' )

			self.language = language
			self.start_time = start_time
			self.end_time = end_time

			# Transcription Instructions
			prompt_parts: List[ str ] = [
				'Transcribe the spoken content in this audio accurately.',
				'Return only the transcript unless the supplied instructions '
				'require additional formatting.', ]

			# Spoken-Language Hint
			if self.language and self.language != 'Auto Detect':
				prompt_parts.append(
					f'The expected spoken language is {self.language}.' )

			# Audio Time Range
			if self.start_time > 0.0 and self.end_time > 0.0:
				prompt_parts.append(
					f'Transcribe only the segment from {self.start_time} seconds '
					f'through {self.end_time} seconds.' )

			elif self.start_time > 0.0:
				prompt_parts.append(
					f'Begin transcription at {self.start_time} seconds.' )

			elif self.end_time > 0.0:
				prompt_parts.append(
					f'Stop transcription at {self.end_time} seconds.' )

			self.prompt = '\n'.join( prompt_parts )
			return self.prompt
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Transcription'
			exception.method = 'build_prompt( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception

	def build_generation_config( self, temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, max_tokens: Optional[ int ]=0 ) -> Dict[ str, Any ]:
		"""Build the transcription generation configuration.

		Purpose:
			Constructs the Gemini Interactions generation configuration
			from supported inference parameters and stop sequences.

		Args:
			temperature (Optional[float]): Sampling temperature from 0 to 2.
				Defaults to None, which omits the provider parameter.
			top_p (Optional[float]): Top-p sampling value from 0 to 1.
				Defaults to None, which omits the provider parameter.
			max_tokens (Optional[int]): Nonnegative output-token limit.
				Defaults to zero. Zero or None omits the provider parameter.

		Returns:
			Dict[str, Any]: Gemini Interactions generation configuration.

		Raises:
			Error: Raised when an inference parameter is invalid.
		"""
		try:
			if temperature is not None and (
				type( temperature ) not in ( int, float ) or not 0 <= temperature <= 2 ):
				raise ValueError( 'temperature must be between 0 and 2.' )

			if top_p is not None and (
				type( top_p ) not in ( int, float ) or not 0 <= top_p <= 1 ):
				raise ValueError( 'top_p must be between 0 and 1.' )

			if max_tokens is not None and (
				type( max_tokens ) is not int or max_tokens < 0 ):
				raise ValueError( 'max_tokens must be a nonnegative integer.' )

			self.temperature = temperature
			self.top_p = top_p
			self.max_tokens = max_tokens
			self.generation_config = { }

			# Temperature
			if self.temperature is not None:
				self.generation_config[ 'temperature' ] = self.temperature

			# Top P
			if self.top_p is not None:
				self.generation_config[ 'top_p' ] = self.top_p

			# Output-Token Limit
			if self.max_tokens:
				self.generation_config[ 'max_output_tokens' ] = self.max_tokens

			# Stop Sequences
			if self.stops:
				self.generation_config[ 'stop_sequences' ] = self.stops.copy( )

			return self.generation_config
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Transcription'
			exception.method = 'build_generation_config( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception

	def transcribe( self, path: str, model: str='gemini-3.6-flash', language: Optional[ str ]='', mime_type: Optional[ str ]='', temperature: Optional[ float ]=None, top_p: Optional[ float ]=None, frequency: Optional[ float ]=None, presence: Optional[ float ]=None, max_tokens: Optional[ int ]=None, start_time: float=0.0, end_time: float=0.0, instruct: Optional[ str ]=None ) -> str:
		"""Transcribe audio through the Gemini Interactions API.

		Purpose:
			Resolves the source audio MIME type, constructs the transcription
			prompt and generation configuration, executes the shared audio
			workflow, and returns the generated transcript.

			The shared execution function uploads the audio, waits for file
			processing, submits the multimodal request, captures the response,
			and attempts to delete the temporary remote file.

		Args:
			path (str): Nonempty local source audio-file path.
			model (str): Gemini audio-understanding model.
				Defaults to 'gemini-3.6-flash'.
			language (Optional[str]): Spoken-language hint.
				Defaults to an empty string.
			mime_type (Optional[str]): Explicit audio MIME type.
				Defaults to an empty string. None or an empty string
				enables extension-based MIME-type detection.
			temperature (Optional[float]): Sampling temperature from 0 to 2.
				Defaults to None, retaining the existing instance value.
			top_p (Optional[float]): Top-p sampling value from 0 to 1.
				Defaults to None, retaining the existing instance value.
			frequency (Optional[float]): Frequency penalty compatibility parameter.
				Must be zero or None. Defaults to None.
			presence (Optional[float]): Presence penalty compatibility parameter.
				Must be zero or None. Defaults to None.
			max_tokens (Optional[int]): Nonnegative output-token limit.
				Defaults to None, retaining the existing instance value.
				Zero omits the provider parameter.
			start_time (float): Nonnegative starting timestamp in seconds.
				Defaults to zero.
			end_time (float): Nonnegative ending timestamp in seconds.
				Defaults to zero, representing no ending constraint.
				A positive value must exceed start_time.
			instruct (Optional[str]): System instructions.
				Defaults to None, retaining the existing instance value.
				An empty string clears the existing instructions.

		Returns:
			str: Generated transcription text.

		Raises:
			Error: Raised when argument validation, MIME-type resolution,
				request construction, file processing, provider execution,
				or transcript extraction fails.
		"""
		try:
			# Reset Response State
			self.transcript = None
			self.response = None
			self.interaction = None
			self.content_response = None
			self.uploaded_file = None
			self.file_uri = None
			self.uploaded_mime_type = None
			self.request = { }
			self.generation_config = { }

			# Source Audio
			self.normalize_mime_type( path=path, mime_type=mime_type )

			# Gemini Model
			if model not in self.model_options:
				raise ValueError( f'Unsupported Gemini model: {model}' )

			self.model = model

			# Compatibility Penalties
			if frequency is not None:
				if type( frequency ) not in ( int, float ) or frequency != 0:
					raise ValueError( 'frequency must be zero.' )

				self.frequency_penalty = frequency

			if presence is not None:
				if type( presence ) not in ( int, float ) or presence != 0:
					raise ValueError( 'presence must be zero.' )

				self.presence_penalty = presence

			# System Instructions
			if instruct is not None:
				if not isinstance( instruct, str ):
					raise TypeError( 'instruct must be a string.' )

				self.instructions = instruct

			# Transcription Prompt
			self.build_prompt( language=language, start_time=start_time,
				end_time=end_time )

			# Generation Configuration
			self.build_generation_config(
				temperature=temperature if temperature is not None else self.temperature,
				top_p=top_p if top_p is not None else self.top_p,
				max_tokens=max_tokens if max_tokens is not None else self.max_tokens )

			# Execute Audio Interaction
			execute_audio_interaction( self )

			# Extract Transcript
			self.transcript = self.interaction.output_text

			if not self.transcript or self.transcript.isspace( ):
				self.transcript = None
				raise ValueError( 'Gemini returned an empty transcription.' )

			return self.transcript
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Transcription'
			exception.method = 'transcribe( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception



class Translation( Gemini ):
	"""Gemini audio-translation wrapper.

	Purpose:
		Translates spoken audio into target-language text through the Gemini
		Interactions API. Resolves audio MIME types, constructs translation
		prompts, configures inference parameters, and executes multimodal
		audio requests through the shared audio-interaction function.

	Attributes:
		client (Optional[genai.Client]): Active Gemini SDK client.
		http_options (HttpOptions): Gemini client HTTP configuration.
		target_language (Optional[str]): Requested translation language.
		source_language (Optional[str]): Spoken source-language hint.
		file_path (Optional[str]): Local source audio-file path.
		mime_type (Optional[str]): Source audio MIME type.
		translation (Optional[str]): Generated target-language text.
		uploaded_file (Optional[File]): Most recently uploaded Gemini file.
		interaction (Optional[interactions.Interaction]): Latest Gemini Interaction.
		response (Optional[interactions.Interaction]): Latest provider response.
		generation_config (Dict[str, Any]): Interactions generation configuration.
		end_time (float): Translation ending timestamp in seconds.
		file_uri (Optional[str]): URI assigned to the uploaded audio file.
		request (Dict[str, Any]): Gemini Interactions request configuration.
		start_time (float): Translation starting timestamp in seconds.
		uploaded_mime_type (Optional[str]): MIME type of the uploaded audio.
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

	def __init__( self, n: int=1, model: str='gemini-3.6-flash', temperature: float=0.8,
		top_p: float=0.9, frequency: float=0.0, presence: float=0.0,
		max_tokens: int=10000, instruct: Optional[ str ]='' ) -> None:
		"""Initialize the translation wrapper.

		Purpose:
			Initializes translation settings, language attributes, inference
			parameters, audio-file attributes, request configuration,
			and response state.

		Args:
			n (int): Candidate-count compatibility parameter. Defaults to 1.
			model (str): Gemini audio-understanding model.
				Defaults to 'gemini-3.6-flash'.
			temperature (float): Sampling temperature from 0 to 2.
				Defaults to 0.8.
			top_p (float): Top-p sampling value from 0 to 1.
				Defaults to 0.9.
			frequency (float): Frequency penalty compatibility parameter.
				Defaults to 0.0. Not submitted to the provider.
			presence (float): Presence penalty compatibility parameter.
				Defaults to 0.0. Not submitted to the provider.
			max_tokens (int): Nonnegative output-token limit.
				Defaults to 10000. Zero omits the provider parameter.
			instruct (Optional[str]): System instructions.
				Defaults to an empty string.

		Returns:
			None: Initializes the instance attributes.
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
		self.source_language = ''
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
		"""Return configured translation models.

		Purpose:
			Provides the Gemini audio-understanding model identifiers
			exposed by the Jeni Audio mode.

		Returns:
			List[str]: Available translation model identifiers.
		"""
		return [ 'gemini-3.6-flash', 'gemini-3.1-pro-preview',
			'gemini-3.5-flash-lite', 'gemini-3.8-flash', ]

	@property
	def language_options( self ) -> List[ str ]:
		"""Return translation language options.

		Purpose:
			Provides the source and target language selections
			exposed by the Jeni Audio mode.

		Returns:
			List[str]: Available translation language selections.
		"""
		return [ 'English', 'Spanish', 'French', 'German', 'Italian',
			'Portuguese', 'Dutch', 'Russian', 'Ukrainian', 'Polish',
			'Arabic', 'Hebrew', 'Hindi', 'Bengali', 'Urdu', 'Chinese',
			'Japanese', 'Korean', 'Vietnamese', 'Thai', 'Indonesian',
			'Filipino', ]

	@property
	def mime_options( self ) -> List[ str ]:
		"""Return configured audio MIME types.

		Purpose:
			Provides the audio MIME-type selections exposed by
			the Jeni Audio mode.

		Returns:
			List[str]: Available audio MIME types.
		"""
		return [ 'audio/wav', 'audio/mpeg', 'audio/mp3',
			'audio/mp4', 'audio/x-m4a', 'audio/aac',
			'audio/ogg', 'audio/flac', 'audio/webm', ]

	def normalize_mime_type( self, path: str, mime_type: Optional[ str ]='' ) -> str:
		"""Resolve the source audio MIME type.

		Purpose:
			Validates the source path and preserves an explicitly supplied
			MIME type. Determines the MIME type from the file extension
			when an explicit MIME type is not supplied.

		Args:
			path (str): Nonempty local audio-file path.
			mime_type (Optional[str]): Explicit audio MIME type.
				Defaults to an empty string. None or an empty string
				enables extension-based MIME-type detection.

		Returns:
			str: Source audio MIME type.

		Raises:
			Error: Raised when the path or MIME type is invalid.
		"""
		try:
			throw_if( 'path', path )
			self.file_path = path
			self.mime_type = mime_type
			if self.mime_type is None or self.mime_type == '':
				mime_types = { '.wav': 'audio/wav', '.mp3': 'audio/mpeg', '.mpeg': 'audio/mpeg',
					'.mp4': 'audio/mp4', '.m4a': 'audio/mp4', '.aac': 'audio/aac',
					'.ogg': 'audio/ogg', '.oga': 'audio/ogg', '.flac': 'audio/flac',
					'.webm': 'audio/webm', }

				self.mime_type = mime_types.get(
					Path( self.file_path ).suffix.lower( ) )

			if self.mime_type not in self.mime_options:
				raise ValueError( f'Unsupported audio MIME type: {self.mime_type}' )

			return self.mime_type
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Translation'
			exception.method = 'normalize_mime_type( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception

	def build_prompt( self, target_language: str, source_language: Optional[ str ]='',
		start_time: float=0.0, end_time: float=0.0 ) -> str:
		"""Build the audio-translation prompt.

		Purpose:
			Constructs translation instructions for the requested target
			language with optional source-language and time-range constraints.

			Time constraints are communicated through the prompt without
			modifying or physically segmenting the source audio.

		Args:
			target_language (str): Nonempty target-language name.
			source_language (Optional[str]): Spoken source-language hint.
				Defaults to an empty string. None, an empty string,
				or 'Auto Detect' omits the source-language instruction.
			start_time (float): Nonnegative starting timestamp in seconds.
				Defaults to zero.
			end_time (float): Nonnegative ending timestamp in seconds.
				Defaults to zero, which omits the ending constraint.
				A positive value must exceed start_time.

		Returns:
			str: Complete translation prompt.

		Raises:
			Error: Raised when a language argument or timestamp is invalid.
		"""
		try:
			throw_if( 'target_language', target_language )
			if source_language is not None and not isinstance( source_language, str ):
				raise TypeError( 'source_language must be a string.' )

			if type( start_time ) not in ( int, float ) or not math.isfinite( start_time ) or start_time < 0:
				raise ValueError( 'start_time must be a finite nonnegative number.' )

			if type( end_time ) not in ( int, float ) or not math.isfinite( end_time ) or end_time < 0:
				raise ValueError( 'end_time must be a finite nonnegative number.' )

			if end_time and end_time <= start_time:
				raise ValueError( 'Audio end time must follow start time.' )

			self.target_language = target_language
			self.source_language = source_language
			self.start_time = start_time
			self.end_time = end_time
			prompt_parts: List[ str ] = [ f'Translate all spoken content in this audio into '
			                              f'{self.target_language}.',
				'Return only the translated text unless the supplied '
				'instructions require additional formatting.',
				'Preserve the original meaning, tone, names, numbers, '
				'and technical terminology.', ]

			if self.source_language and self.source_language != 'Auto Detect':
				prompt_parts.append(
					f'The expected source language is {self.source_language}.' )

			if self.start_time > 0.0 and self.end_time > 0.0:
				prompt_parts.append(
					f'Translate only the segment from {self.start_time} seconds '
					f'through {self.end_time} seconds.' )

			elif self.start_time > 0.0:
				prompt_parts.append(
					f'Begin translation at {self.start_time} seconds.' )

			elif self.end_time > 0.0:
				prompt_parts.append(
					f'Stop translation at {self.end_time} seconds.' )

			self.prompt = '\n'.join( prompt_parts )
			return self.prompt
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Translation'
			exception.method = 'build_prompt( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception

	def build_generation_config( self, temperature: Optional[ float ]=None,
		top_p: Optional[ float ]=None, max_tokens: Optional[ int ]=0 ) -> Dict[ str, Any ]:
		"""Build the translation generation configuration.

		Purpose:
			Constructs the Gemini Interactions generation configuration
			from supported inference parameters and stop sequences.

		Args:
			temperature (Optional[float]): Sampling temperature from 0 to 2.
				Defaults to None, which omits the provider parameter.
			top_p (Optional[float]): Top-p sampling value from 0 to 1.
				Defaults to None, which omits the provider parameter.
			max_tokens (Optional[int]): Nonnegative output-token limit.
				Defaults to zero. Zero or None omits the provider parameter.

		Returns:
			Dict[str, Any]: Gemini Interactions generation configuration.

		Raises:
			Error: Raised when an inference parameter is invalid.
		"""
		try:
			if temperature is not None and (
				type( temperature ) not in ( int, float ) or not 0 <= temperature <= 2 ):
				raise ValueError( 'temperature must be between 0 and 2.' )

			if top_p is not None and (
				type( top_p ) not in ( int, float ) or not 0 <= top_p <= 1 ):
				raise ValueError( 'top_p must be between 0 and 1.' )

			if max_tokens is not None and (
				type( max_tokens ) is not int or max_tokens < 0 ):
				raise ValueError( 'max_tokens must be a nonnegative integer.' )

			self.temperature = temperature
			self.top_p = top_p
			self.max_tokens = max_tokens
			self.generation_config = { }
			if self.temperature is not None:
				self.generation_config[ 'temperature' ] = self.temperature

			if self.top_p is not None:
				self.generation_config[ 'top_p' ] = self.top_p

			if self.max_tokens:
				self.generation_config[ 'max_output_tokens' ] = self.max_tokens

			if self.stops:
				self.generation_config[ 'stop_sequences' ] = self.stops.copy( )

			return self.generation_config
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Translation'
			exception.method = 'build_generation_config( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception

	def translate( self, path: str, target_language: str, model: str='gemini-3.6-flash',
		source_language: Optional[ str ]='', mime_type: Optional[ str ]='',
		temperature: Optional[ float ]=None, top_p: Optional[ float ]=None,
		frequency: Optional[ float ]=None, presence: Optional[ float ]=None,
		max_tokens: Optional[ int ]=None, start_time: float=0.0, end_time: float=0.0,
		instruct: Optional[ str ]=None ) -> str:
		"""Translate audio through the Gemini Interactions API.

		Purpose:
			Resolves the source audio MIME type, constructs the translation
			prompt and generation configuration, executes the shared audio
			workflow, and returns the generated target-language text.

			The shared execution function uploads the audio, waits for file
			processing, submits the multimodal request, captures the response,
			and attempts to delete the temporary remote file.

		Args:
			path (str): Nonempty local source audio-file path.
			target_language (str): Nonempty target-language name.
			model (str): Gemini audio-understanding model.
				Defaults to 'gemini-3.6-flash'.
			source_language (Optional[str]): Spoken source-language hint.
				Defaults to an empty string.
			mime_type (Optional[str]): Explicit audio MIME type.
				Defaults to an empty string. None or an empty string
				enables extension-based MIME-type detection.
			temperature (Optional[float]): Sampling temperature from 0 to 2.
				Defaults to None, retaining the existing instance value.
			top_p (Optional[float]): Top-p sampling value from 0 to 1.
				Defaults to None, retaining the existing instance value.
			frequency (Optional[float]): Frequency penalty compatibility parameter.
				Must be zero or None. Defaults to None.
			presence (Optional[float]): Presence penalty compatibility parameter.
				Must be zero or None. Defaults to None.
			max_tokens (Optional[int]): Nonnegative output-token limit.
				Defaults to None, retaining the existing instance value.
				Zero omits the provider parameter.
			start_time (float): Nonnegative starting timestamp in seconds.
				Defaults to zero.
			end_time (float): Nonnegative ending timestamp in seconds.
				Defaults to zero, representing no ending constraint.
				A positive value must exceed start_time.
			instruct (Optional[str]): System instructions.
				Defaults to None, retaining the existing instance value.
				An empty string clears the existing instructions.

		Returns:
			str: Generated target-language translation.

		Raises:
			Error: Raised when argument validation, MIME-type resolution,
				request construction, file processing, provider execution,
				or translation extraction fails.
		"""
		try:
			self.translation = None
			self.response = None
			self.interaction = None
			self.content_response = None
			self.uploaded_file = None
			self.file_uri = None
			self.uploaded_mime_type = None
			self.request = { }
			self.generation_config = { }
			self.normalize_mime_type( path=path, mime_type=mime_type )
			if model not in self.model_options:
				raise ValueError( f'Unsupported Gemini model: {model}' )

			self.model = model
			if frequency is not None:
				if type( frequency ) not in ( int, float ) or frequency != 0:
					raise ValueError( 'frequency must be zero.' )

				self.frequency_penalty = frequency

			if presence is not None:
				if type( presence ) not in ( int, float ) or presence != 0:
					raise ValueError( 'presence must be zero.' )

				self.presence_penalty = presence
			if instruct is not None:
				if not isinstance( instruct, str ):
					raise TypeError( 'instruct must be a string.' )

				self.instructions = instruct
			self.build_prompt( target_language=target_language,
				source_language=source_language, start_time=start_time,
				end_time=end_time )
			self.build_generation_config(
				temperature=temperature if temperature is not None else self.temperature,
				top_p=top_p if top_p is not None else self.top_p,
				max_tokens=max_tokens if max_tokens is not None else self.max_tokens )
			execute_audio_interaction( self )
			self.translation = self.interaction.output_text

			if not self.translation or self.translation.isspace( ):
				self.translation = None
				raise ValueError( 'Gemini returned an empty audio translation.' )

			return self.translation
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Translation'
			exception.method = 'translate( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception


class Files( Gemini ):
	"""Gemini file and document workflow wrapper.

	Purpose:
		Manages Gemini Files API resources, lists Google Cloud Storage
		objects, analyzes local documents, and executes Google Search
		and Google Maps grounded requests through the Gemini Interactions API.

	Attributes:
		client (Optional[genai.Client]): Active Google Gen AI client.
		storage_client (Optional[storage.Client]): Google Cloud Storage client.
		project_id (Optional[str]): Google Cloud project identifier.
		project_location (Optional[str]): Google Cloud location.
		file_id (Optional[str]): Active Gemini file resource name.
		bucket_id (Optional[str]): Selected Google Cloud Storage bucket.
		display_name (Optional[str]): Uploaded file display name.
		mime_type (Optional[str]): Active file MIME type.
		file_path (Optional[str]): Active local file path.
		file_list (List[str]): Google Cloud Storage object names.
		file_paths (List[str]): Local document paths.
		file_lists (List[File]): Gemini file resource collection.
		response (Optional[Any]): Latest provider response.
		interaction (Optional[interactions.Interaction]): Latest Interaction.
		use_vertex (bool): Vertex AI compatibility setting.
		collections (Dict[str, str]): Compatibility collection mapping.
		documents (Dict[str, str]): Compatibility document mapping.
		bucket (Optional[storage.Bucket]): Selected Cloud Storage bucket.
		contents (List[Dict[str, Any]]): Document input blocks.
		files (List[str]): Cached Gemini file resource names.
		generation_config (Dict[str, Any]): Interactions generation settings.
		grounding_sources (List[Dict[str, Any]]): Grounding source collection.
		http_options (HttpOptions): Client API version configuration.
		media_resolution (str): Selected media-resolution setting.
		output_text (str): Latest generated text.
		prefix (str): Cloud Storage object prefix.
		request (Dict[str, Any]): Prepared Interactions request.
		tool_type (str): Selected grounding tool.
		upload_config (Optional[types.UploadFileConfig]): File upload configuration.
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
	contents: List[ Dict[ str, Any ] ]
	files: List[ str ]
	generation_config: Dict[ str, Any ]
	grounding_sources: List[ Dict[ str, Any ] ]
	http_options: HttpOptions
	media_resolution: str
	output_text: str
	prefix: str
	request: Dict[ str, Any ]
	tool_type: str
	upload_config: Optional[ types.UploadFileConfig ]

	def __init__( self, model: str='gemini-3.6-flash' ) -> None:
		"""Initialize the Files wrapper.

		Purpose:
			Initializes provider configuration, file attributes, storage
			attributes, document collections, and response state.

		Args:
			model (str): Default Gemini document-understanding model.
				Defaults to 'gemini-3.6-flash'.

		Returns:
			None: Initializes the instance attributes.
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
		self.contents = [ ]
		self.generation_config = { }
		self.tool_config = [ ]
		self.grounding_sources = [ ]
		self.bucket = None
		self.media_resolution = 'media_resolution_medium'
		self.output_text = ''
		self.prefix = ''
		self.request = { }
		self.tool_type = ''
		self.upload_config = None

	@property
	def file_options( self ) -> List[ str ]:
		"""Return cached Gemini file resource names.

		Purpose:
			Exposes the most recent successful Gemini file listing
			without initiating another provider request.

		Returns:
			List[str]: Cached Gemini file resource names.
		"""
		return self.files.copy( )

	@property
	def model_options( self ) -> List[ str ]:
		"""Return configured document-understanding models.

		Purpose:
			Provides the Gemini model identifiers exposed by the
			Jeni document and file interfaces.

		Returns:
			List[str]: Available Gemini model identifiers.
		"""
		return [ 'gemini-3.6-flash', 'gemini-3.5-flash-lite',
			'gemini-3.1-pro-preview', 'gemini-3.1-flash-lite',
			'gemini-3.8-flash', 'gemini-2.5-flash-lite', ]

	@property
	def include_options( self ) -> List[ str ]:
		"""Return compatibility include options.

		Purpose:
			Preserves the include-option identifiers consumed by
			existing Jeni interface controls.

		Returns:
			List[str]: Application compatibility include options.
		"""
		return [ 'file_search_call.results', 'message.input_image.image_url',
			'message.output_text.logprobs', 'reasoning.encrypted_content', ]

	@property
	def reasoning_options( self ) -> List[ str ]:
		"""Return configured thinking-level selections.

		Purpose:
			Provides the thinking-level selections exposed by
			the existing document interface.

		Returns:
			List[str]: Available interface thinking-level values.
		"""
		return [ 'THINKING_LEVEL_UNSPECIFIED', 'MINIMAL',
			'LOW', 'MEDIUM', 'HIGH', ]

	@property
	def choice_options( self ) -> List[ str ]:
		"""Return configured tool-choice selections.

		Purpose:
			Preserves the tool-selection modes consumed by
			the existing application interface.

		Returns:
			List[str]: Available interface tool-choice values.
		"""
		return [ 'AUTO', 'ANY', 'NONE', 'VALIDATED', ]

	@property
	def tool_options( self ) -> List[ str ]:
		"""Return configured Interactions tools.

		Purpose:
			Provides the document tool identifiers exposed by
			the Jeni interface.

		Returns:
			List[str]: Available tool identifiers.
		"""
		return [ 'google_search', 'google_maps',
			'url_context', 'code_execution', ]

	@property
	def modality_options( self ) -> List[ str ]:
		"""Return configured response modalities.

		Purpose:
			Provides the text-response modality supported
			by the document-generation workflow.

		Returns:
			List[str]: Available response modality values.
		"""
		return [ 'TEXT', ]

	@property
	def media_options( self ) -> List[ str ]:
		"""Return configured media-resolution selections.

		Purpose:
			Preserves the media-resolution options consumed
			by existing application controls.

		Returns:
			List[str]: Available media-resolution values.
		"""
		return [ 'media_resolution_high',
			'media_resolution_medium',
			'media_resolution_low', ]

	def create_client( self ) -> genai.Client:
		"""Create the Google Gen AI client.

		Purpose:
			Initializes the Gemini Developer API client using
			the inherited API credential and HTTP configuration.

		Returns:
			genai.Client: Configured Gemini API client.

		Raises:
			Error: Raised when client initialization fails.
		"""
		try:
			self.client = genai.Client( vertexai=False,
				api_key=self.api_key, http_options=self.http_options )

			return self.client
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Files'
			exception.method = 'create_client( self ) -> genai.Client'
			Logger( ).write( exception )
			raise exception

	def normalize_mime_type( self, filepath: str ) -> str:
		"""Resolve the MIME type of a local file.

		Purpose:
			Determines the MIME type from the local file path
			using standard MIME mappings and application fallbacks.

		Args:
			filepath (str): Nonempty local file path.

		Returns:
			str: Resolved MIME type, or application/octet-stream
				when the file type cannot be determined.

		Raises:
			Error: Raised when path validation or MIME resolution fails.
		"""
		try:
			throw_if( 'filepath', filepath )
			self.file_path = filepath
			self.mime_type = mimetypes.guess_type( self.file_path )[ 0 ]
			if self.mime_type:
				return self.mime_type
			mime_types = { '.pdf': 'application/pdf', '.txt': 'text/plain', '.md': 'text/markdown',
				'.docx': 'application/vnd.openxmlformats-officedocument.wordprocessingml.document',
				'.csv': 'text/csv', '.json': 'application/json', '.png': 'image/png',
				'.jpg': 'image/jpeg', '.jpeg': 'image/jpeg', '.webp': 'image/webp', }

			self.mime_type = mime_types.get(
				Path( self.file_path ).suffix.lower( ),
				'application/octet-stream' )
			return self.mime_type
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Files'
			exception.method = 'normalize_mime_type( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception

	def upload( self, filepath: str, name: Optional[ str ]=None ) -> File:
		"""Upload a local file through the Gemini Files API.

		Purpose:
			Uploads a local file with an optional display name
			and returns its Gemini file resource.

		Args:
			filepath (str): Nonempty local file path.
			name (Optional[str]): Optional nonempty display name.
				Defaults to None, which omits the display name.

		Returns:
			File: Uploaded Gemini file resource.

		Raises:
			Error: Raised when validation or file upload fails.
		"""
		try:
			throw_if( 'filepath', filepath )
			if name is not None and (
				not isinstance( name, str ) or not name or name.isspace( ) ):
				raise ValueError( 'name must be a nonempty string.' )

			self.file_path = filepath
			self.display_name = name
			self.upload_config = None
			self.response = None
			if self.display_name is not None:
				self.upload_config = types.UploadFileConfig(
					display_name=self.display_name )

			self.create_client( )
			self.response = self.client.files.upload(
				file=self.file_path, config=self.upload_config )
			return self.response
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Files'
			exception.method = 'upload( self, **args ) -> File'
			Logger( ).write( exception )
			raise exception

	def list_files( self ) -> List[ File ]:
		"""List uploaded Gemini file resources.

		Purpose:
			Retrieves Gemini Files API resources across available
			result pages and caches their resource names separately
			from Google Cloud Storage object names.

		Returns:
			List[File]: Uploaded Gemini file resources.

		Raises:
			Error: Raised when the provider listing fails.
		"""
		try:
			self.response = None
			self.create_client( )
			self.response = list( self.client.files.list( ) )
			self.files = [ item.name for item in self.response ]
			return self.response
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Files'
			exception.method = 'list_files( self ) -> List[ File ]'
			Logger( ).write( exception )
			raise exception

	def list( self, model: str='gemini-3.6-flash', top_p: float=0.8, top_k: int=50,
		temperature: float=0.5, frequency: float=0.0, presence: float=0.0,
		max_tokens: int=8192, tool_choice: str='auto', stops: Optional[ List[ str ] ]=None,
		tools: Optional[ List[ str ] ]=None, domains: Optional[ List[ str ] ]=None,
		modalities: Optional[ List[ str ] ]=None,
		media_resolution: str='media_resolution_medium' ) -> List[ str ]:
		"""List configured Google Cloud Storage documents.

		Purpose:
			Lists objects in the jeni-financial bucket under the
			regulations prefix. Generation parameters are retained
			as application compatibility settings and are not
			submitted to the Cloud Storage API.

		Args:
			model (str): Retained model identifier.
				Defaults to 'gemini-3.6-flash'.
			top_p (float): Retained top-p setting. Defaults to 0.8.
			top_k (int): Retained top-k setting. Defaults to 50.
			temperature (float): Retained temperature. Defaults to 0.5.
			frequency (float): Retained frequency penalty. Defaults to 0.0.
			presence (float): Retained presence penalty. Defaults to 0.0.
			max_tokens (int): Retained token limit. Defaults to 8192.
			tool_choice (str): Retained tool-choice setting. Defaults to 'auto'.
			stops (Optional[List[str]]): Retained nonempty literal stop
				strings. Defaults to None.
			tools (Optional[List[str]]): Retained tool identifiers.
				Defaults to None.
			domains (Optional[List[str]]): Retained domain selections.
				Defaults to None.
			modalities (Optional[List[str]]): Retained response modalities.
				Defaults to None.
			media_resolution (str): Retained media-resolution setting.
				Defaults to 'media_resolution_medium'.

		Returns:
			List[str]: Cloud Storage object names under the configured prefix.

		Raises:
			Error: Raised when a collection argument is invalid
				or the storage listing fails.
		"""
		try:
			if stops is not None and (
				not isinstance( stops, list )
				or any( not isinstance( item, str ) or not item for item in stops ) ):
				raise ValueError( 'Expected nonempty stop strings.' )

			if tools is not None and not isinstance( tools, list ):
				raise TypeError( 'tools must be a list.' )

			if domains is not None and not isinstance( domains, list ):
				raise TypeError( 'domains must be a list.' )

			if modalities is not None and not isinstance( modalities, list ):
				raise TypeError( 'modalities must be a list.' )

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
			self.response = None
			self.storage_client = storage.Client( )
			self.bucket = self.storage_client.bucket(
				bucket_name=self.bucket_id )

			self.file_list = [ blob.name for blob in
				self.bucket.list_blobs( prefix=self.prefix ) ]

			self.response = self.file_list
			return self.file_list
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Files'
			exception.method = 'list( self, **args ) -> List[ str ]'
			Logger( ).write( exception )
			raise exception

	def retrieve( self, file_id: str ) -> File:
		"""Retrieve a Gemini file resource.

		Purpose:
			Retrieves metadata for an uploaded Gemini file
			without modifying its contents.

		Args:
			file_id (str): Gemini resource name in files/{id} format.

		Returns:
			File: Retrieved Gemini file resource.

		Raises:
			Error: Raised when the resource name is invalid
				or the provider retrieval fails.
		"""
		try:
			throw_if( 'file_id', file_id )
			if not re.fullmatch( r'files/[A-Za-z0-9_-]+', file_id ):
				raise ValueError( 'Invalid Gemini file resource name.' )

			self.file_id = file_id
			self.response = None
			self.create_client( )
			self.response = self.client.files.get( name=self.file_id )
			return self.response
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Files'
			exception.method = 'retrieve( self, **args ) -> File'
			Logger( ).write( exception )
			raise exception

	def build_generation_config( self, temperature: Optional[ float ]=None,
		top_p: Optional[ float ]=None, max_tokens: Optional[ int ]=0,
		stops: Optional[ List[ str ] ]=None ) -> Dict[ str, Any ]:
		"""Build the Interactions generation configuration.

		Purpose:
			Constructs the provider generation configuration using
			supported sampling parameters, token limits, and literal
			stop sequences.

		Args:
			temperature (Optional[float]): Sampling temperature from 0 to 2.
				Defaults to None, which omits the provider parameter.
			top_p (Optional[float]): Top-p sampling value from 0 to 1.
				Defaults to None, which omits the provider parameter.
			max_tokens (Optional[int]): Nonnegative output-token limit.
				Defaults to zero. Zero or None omits the provider parameter.
			stops (Optional[List[str]]): Nonempty literal stop strings.
				Defaults to None. Whitespace-only sequences are permitted.

		Returns:
			Dict[str, Any]: Gemini Interactions generation configuration.

		Raises:
			Error: Raised when an inference parameter is invalid.
		"""
		try:
			if temperature is not None and (
				type( temperature ) not in ( int, float )
				or not 0 <= temperature <= 2 ):
				raise ValueError( 'temperature must be between 0 and 2.' )

			if top_p is not None and (
				type( top_p ) not in ( int, float )
				or not 0 <= top_p <= 1 ):
				raise ValueError( 'top_p must be between 0 and 1.' )

			if max_tokens is not None and (
				type( max_tokens ) is not int or max_tokens < 0 ):
				raise ValueError( 'max_tokens must be a nonnegative integer.' )

			if stops is not None and (
				not isinstance( stops, list )
				or any( not isinstance( item, str ) or not item for item in stops ) ):
				raise ValueError( 'Expected nonempty stop strings.' )

			self.temperature = temperature
			self.top_p = top_p
			self.max_tokens = max_tokens
			self.stops = stops.copy( ) if stops is not None else [ ]
			self.generation_config = { }
			if self.temperature is not None:
				self.generation_config[ 'temperature' ] = self.temperature

			if self.top_p is not None:
				self.generation_config[ 'top_p' ] = self.top_p

			if self.max_tokens:
				self.generation_config[ 'max_output_tokens' ] = self.max_tokens

			if self.stops:
				self.generation_config[ 'stop_sequences' ] = self.stops

			return self.generation_config
		except Exception as e:
			if isinstance( e, Error ):
				raise

			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Files'
			exception.method = 'build_generation_config( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception

	def build_document_block( self, filepath: str ) -> Dict[ str, Any ]:
		"""Build an inline Interactions document block.

		Purpose:
			Reads local document content and constructs the appropriate
			text, PDF, or image input block. Extracts DOCX paragraph text
			and encodes binary document content using base64.

		Args:
			filepath (str): Nonempty local document path.

		Returns:
			Dict[str, Any]: Gemini Interactions document input block.

		Raises:
			Error: Raised when the path, document format, document
				content, or inline size is invalid.
		"""
		try:
			self.normalize_mime_type( filepath )
			path = Path( self.file_path )
			if path.suffix.lower( ) == '.docx':
				with ZipFile( path ) as archive:
					if archive.getinfo( 'word/document.xml' ).file_size > 50_000_000:
						raise ValueError( 'Document text exceeds the inline size limit.' )

					root = ElementTree.fromstring( archive.read( 'word/document.xml' ) )
				paragraphs = [ ''.join( run.text or '' for run in paragraph.iterfind( './/{*}t' ) )
					for paragraph in root.iterfind( './/{*}p' ) ]

				document_text = '\n'.join( paragraphs )
				if not document_text or document_text.isspace( ):
					raise ValueError( 'The document contains no text.' )

				return { 'type': 'text', 'text': document_text }

			if path.stat( ).st_size > 50_000_000:
				raise ValueError( 'File exceeds the inline limit. Use the Files API.' )
			if self.mime_type in ('text/plain', 'text/markdown', 'text/csv', 'application/json'):
				document_text = path.read_text( encoding='utf-8-sig' )
				if not document_text or document_text.isspace( ):
					raise ValueError( 'The document contains no text.' )

				return { 'type': 'text', 'text': document_text }

			if self.mime_type == 'application/pdf':
				kind = 'document'

			elif self.mime_type in ( 'image/png', 'image/jpeg', 'image/webp' ):
				kind = 'image'

			else:
				raise ValueError( f'Unsupported inline document: {self.mime_type}' )

			file_bytes = path.read_bytes( )
			if not file_bytes:
				raise ValueError( 'The document contains no data.' )

			file_data = base64.b64encode( file_bytes ).decode( 'utf-8' )
			return { 'type': kind,
				'data': file_data, 'mime_type': self.mime_type, }
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Files'
			exception.method = 'build_document_block( self, **args ) -> Dict[ str, Any ]'
			Logger( ).write( exception )
			raise exception

	def execute_document_interaction( self, prompt: str, filepaths: List[ str ], model: str,
		temperature: Optional[ float ]=None, top_p: Optional[ float ]=None,
		frequency: Optional[ float ]=0.0, presence: Optional[ float ]=0.0,
		max_tokens: Optional[ int ]=0, stops: Optional[ List[ str ] ]=None,
		instruct: Optional[ str ]='' ) -> str:
		"""Execute a document Interaction.

		Purpose:
			Constructs inline document input blocks, prepares the
			generation configuration, submits a stateless Gemini
			Interaction, and returns the generated response text.

		Args:
			prompt (str): Nonempty document instruction or question.
			filepaths (List[str]): Nonempty list of local document paths.
			model (str): Configured Gemini model identifier.
			temperature (Optional[float]): Sampling temperature from 0 to 2.
				Defaults to None.
			top_p (Optional[float]): Top-p sampling value from 0 to 1.
				Defaults to None.
			frequency (Optional[float]): Compatibility frequency penalty.
				Must be zero or None. Defaults to 0.0.
			presence (Optional[float]): Compatibility presence penalty.
				Must be zero or None. Defaults to 0.0.
			max_tokens (Optional[int]): Nonnegative output-token limit.
				Defaults to zero. Zero or None omits the parameter.
			stops (Optional[List[str]]): Nonempty literal stop strings.
				Defaults to None.
			instruct (Optional[str]): System instructions.
				Defaults to an empty string.

		Returns:
			str: Generated document response.

		Raises:
			Error: Raised when argument validation, document extraction,
				request construction, or provider execution fails.
		"""
		try:
			self.response = None
			self.interaction = None
			self.content_response = None
			self.output_text = ''
			self.contents = [ ]
			self.request = { }
			self.grounding_sources = [ ]
			throw_if( 'prompt', prompt )
			throw_if( 'filepaths', filepaths )
			throw_if( 'model', model )
			if model not in self.model_options:
				raise ValueError( f'Unsupported Gemini model: {model}' )

			if frequency is not None and (
				type( frequency ) not in ( int, float ) or frequency != 0 ):
				raise ValueError( 'frequency must be zero or None.' )

			if presence is not None and (
				type( presence ) not in ( int, float ) or presence != 0 ):
				raise ValueError( 'presence must be zero or None.' )

			if instruct is not None and not isinstance( instruct, str ):
				raise TypeError( 'instruct must be a string.' )

			# Request Attributes
			self.prompt = prompt
			self.file_paths = filepaths.copy( )
			self.model = model
			self.frequency_penalty = frequency
			self.presence_penalty = presence
			self.instructions = instruct

			# Generation Configuration
			self.build_generation_config( temperature=temperature,
				top_p=top_p, max_tokens=max_tokens, stops=stops )

			self.contents = [ { 'type': 'text', 'text': self.prompt }, ]

			for filepath in self.file_paths:
				self.contents.append( self.build_document_block( filepath ) )

			if sum( len( block.get( 'data', '' ) )
				+ len( block.get( 'text', '' ).encode( 'utf-8' ) )
				for block in self.contents ) > 99_000_000:
				raise ValueError( 'Combined document content exceeds the inline budget. Use the Files API.' )

			self.create_client( )
			self.request = { 'model': self.model, 'input': self.contents,
				'response_format': { 'type': 'text' }, 'store': False, }

			if self.instructions:
				self.request[ 'system_instruction' ] = self.instructions

			if self.generation_config:
				self.request[ 'generation_config' ] = self.generation_config

			self.interaction = self.client.interactions.create( **self.request )
			self.response = self.interaction
			self.content_response = self.interaction
			if not self.interaction.output_text or self.interaction.output_text.isspace( ):
				raise ValueError( 'Gemini returned an empty document response.' )

			self.output_text = self.interaction.output_text
			return self.output_text
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Files'
			exception.method = 'execute_document_interaction( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception

	def summarize( self, prompt: str, filepath: str, model: str='gemini-3.6-flash',
		temperature: Optional[ float ]=None, top_p: Optional[ float ]=None,
		frequency: Optional[ float ]=0.0, presence: Optional[ float ]=0.0,
		max_tokens: Optional[ int ]=0, stops: Optional[ List[ str ] ]=None,
		instruct: Optional[ str ]='' ) -> str:
		"""Summarize a local document.

		Purpose:
			Executes the document-interaction workflow using
			the supplied summarization instruction and local document.

		Args:
			prompt (str): Nonempty summarization instruction.
			filepath (str): Nonempty local document path.
			model (str): Gemini model identifier.
				Defaults to 'gemini-3.6-flash'.
			temperature (Optional[float]): Sampling temperature from 0 to 2.
				Defaults to None.
			top_p (Optional[float]): Top-p sampling value from 0 to 1.
				Defaults to None.
			frequency (Optional[float]): Compatibility frequency penalty.
				Must be zero or None. Defaults to 0.0.
			presence (Optional[float]): Compatibility presence penalty.
				Must be zero or None. Defaults to 0.0.
			max_tokens (Optional[int]): Nonnegative output-token limit.
				Defaults to zero. Zero or None omits the parameter.
			stops (Optional[List[str]]): Nonempty literal stop strings.
				Defaults to None.
			instruct (Optional[str]): System instructions.
				Defaults to an empty string.

		Returns:
			str: Generated document summary.

		Raises:
			Error: Raised when document processing or generation fails.
		"""
		try:
			return self.execute_document_interaction( prompt=prompt, filepaths=[ filepath ],
				model=model, temperature=temperature, top_p=top_p, frequency=frequency,
				presence=presence, max_tokens=max_tokens, stops=stops, instruct=instruct )
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Files'
			exception.method = 'summarize( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception

	def search( self, prompt: str, filepath: str, model: str='gemini-3.6-flash',
		temperature: Optional[ float ]=None, top_p: Optional[ float ]=None,
		frequency: Optional[ float ]=0.0, presence: Optional[ float ]=0.0,
		max_tokens: Optional[ int ]=0, stops: Optional[ List[ str ] ]=None,
		instruct: Optional[ str ]='' ) -> str:
		"""Answer a question about a local document.

		Purpose:
			Executes the document-interaction workflow using
			the supplied question and local document.

		Args:
			prompt (str): Nonempty document question or instruction.
			filepath (str): Nonempty local document path.
			model (str): Gemini model identifier.
				Defaults to 'gemini-3.6-flash'.
			temperature (Optional[float]): Sampling temperature from 0 to 2.
				Defaults to None.
			top_p (Optional[float]): Top-p sampling value from 0 to 1.
				Defaults to None.
			frequency (Optional[float]): Compatibility frequency penalty.
				Must be zero or None. Defaults to 0.0.
			presence (Optional[float]): Compatibility presence penalty.
				Must be zero or None. Defaults to 0.0.
			max_tokens (Optional[int]): Nonnegative output-token limit.
				Defaults to zero. Zero or None omits the parameter.
			stops (Optional[List[str]]): Nonempty literal stop strings.
				Defaults to None.
			instruct (Optional[str]): System instructions.
				Defaults to an empty string.

		Returns:
			str: Generated document response.

		Raises:
			Error: Raised when document processing or generation fails.
		"""
		try:
			return self.execute_document_interaction( prompt=prompt, filepaths=[ filepath ],
				model=model, temperature=temperature, top_p=top_p, frequency=frequency,
				presence=presence, max_tokens=max_tokens, stops=stops, instruct=instruct )
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Files'
			exception.method = 'search( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception

	def survey( self, prompt: str, filepaths: List[ str ], model: str='gemini-3.6-flash',
		temperature: Optional[ float ]=None, top_p: Optional[ float ]=None,
		frequency: Optional[ float ]=0.0, presence: Optional[ float ]=0.0,
		max_tokens: Optional[ int ]=0, stops: Optional[ List[ str ] ]=None ) -> str:
		"""Analyze multiple local documents.

		Purpose:
			Executes a single stateless document Interaction using
			multiple local documents for analysis and comparison.

		Args:
			prompt (str): Nonempty document instruction or question.
			filepaths (List[str]): Nonempty list of local document paths.
			model (str): Gemini model identifier.
				Defaults to 'gemini-3.6-flash'.
			temperature (Optional[float]): Sampling temperature from 0 to 2.
				Defaults to None.
			top_p (Optional[float]): Top-p sampling value from 0 to 1.
				Defaults to None.
			frequency (Optional[float]): Compatibility frequency penalty.
				Must be zero or None. Defaults to 0.0.
			presence (Optional[float]): Compatibility presence penalty.
				Must be zero or None. Defaults to 0.0.
			max_tokens (Optional[int]): Nonnegative output-token limit.
				Defaults to zero. Zero or None omits the parameter.
			stops (Optional[List[str]]): Nonempty literal stop strings.
				Defaults to None.

		Returns:
			str: Generated multi-document response.

		Raises:
			Error: Raised when document processing or generation fails.
		"""
		try:
			return self.execute_document_interaction( prompt=prompt, filepaths=filepaths,
				model=model, temperature=temperature, top_p=top_p, frequency=frequency,
				presence=presence, max_tokens=max_tokens, stops=stops, instruct=None )
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Files'
			exception.method = 'survey( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception

	def execute_grounded_interaction( self, prompt: str, model: str, tool_type: str,
		temperature: Optional[ float ]=None, top_p: Optional[ float ]=None,
		frequency: Optional[ float ]=0.0, presence: Optional[ float ]=0.0,
		max_tokens: Optional[ int ]=0, stops: Optional[ List[ str ] ]=None,
		instruct: Optional[ str ]='' ) -> str:
		"""Execute a grounded Gemini Interaction.

		Purpose:
			Constructs a stateless text-generation request using
			Google Search or Google Maps as the grounding tool.

		Args:
			prompt (str): Nonempty question or instruction.
			model (str): Configured Gemini model identifier.
			tool_type (str): google_search or google_maps.
			temperature (Optional[float]): Sampling temperature from 0 to 2.
				Defaults to None.
			top_p (Optional[float]): Top-p sampling value from 0 to 1.
				Defaults to None.
			frequency (Optional[float]): Compatibility frequency penalty.
				Must be zero or None. Defaults to 0.0.
			presence (Optional[float]): Compatibility presence penalty.
				Must be zero or None. Defaults to 0.0.
			max_tokens (Optional[int]): Nonnegative output-token limit.
				Defaults to zero. Zero or None omits the parameter.
			stops (Optional[List[str]]): Nonempty literal stop strings.
				Defaults to None.
			instruct (Optional[str]): System instructions.
				Defaults to an empty string.

		Returns:
			str: Generated grounded response.

		Raises:
			Error: Raised when argument validation, request
				construction, or provider execution fails.
		"""
		try:
			self.response = None
			self.interaction = None
			self.content_response = None
			self.output_text = ''
			self.contents = [ ]
			self.request = { }
			self.grounding_sources = [ ]
			throw_if( 'prompt', prompt )
			throw_if( 'model', model )
			throw_if( 'tool_type', tool_type )
			if model not in self.model_options:
				raise ValueError( f'Unsupported Gemini model: {model}' )

			if tool_type not in ( 'google_search', 'google_maps' ):
				raise ValueError( f'Unsupported grounding tool: {tool_type}' )

			if frequency is not None and (
				type( frequency ) not in ( int, float ) or frequency != 0 ):
				raise ValueError( 'frequency must be zero or None.' )

			if presence is not None and (
				type( presence ) not in ( int, float ) or presence != 0 ):
				raise ValueError( 'presence must be zero or None.' )

			if instruct is not None and not isinstance( instruct, str ):
				raise TypeError( 'instruct must be a string.' )

			self.prompt = prompt
			self.model = model
			self.tool_type = tool_type
			self.frequency_penalty = frequency
			self.presence_penalty = presence
			self.instructions = instruct
			self.build_generation_config( temperature=temperature,
				top_p=top_p, max_tokens=max_tokens, stops=stops )

			self.create_client( )
			self.request = { 'model': self.model, 'input': self.prompt,
				'tools': [ { 'type': self.tool_type }, ], 'response_format': { 'type': 'text' },
				'store': False, }

			if self.instructions:
				self.request[ 'system_instruction' ] = self.instructions

			if self.generation_config:
				self.request[ 'generation_config' ] = self.generation_config
			self.interaction = self.client.interactions.create( **self.request )
			self.response = self.interaction
			self.content_response = self.interaction
			if not self.interaction.output_text or self.interaction.output_text.isspace( ):
				raise ValueError( 'Gemini returned an empty grounded response.' )

			self.output_text = self.interaction.output_text
			return self.output_text
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Files'
			exception.method = 'execute_grounded_interaction( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception

	def web_search( self, prompt: str, model: str='gemini-3.6-flash',
		temperature: Optional[ float ]=None, top_p: Optional[ float ]=None,
		frequency: Optional[ float ]=0.0, presence: Optional[ float ]=0.0,
		max_tokens: Optional[ int ]=0, stops: Optional[ List[ str ] ]=None,
		instruct: Optional[ str ]='' ) -> str:
		"""Generate a Google Search-grounded response.

		Purpose:
			Executes the grounded-interaction workflow using
			Google Search as the grounding tool.

		Args:
			prompt (str): Nonempty question or instruction.
			model (str): Gemini model identifier.
				Defaults to 'gemini-3.6-flash'.
			temperature (Optional[float]): Sampling temperature from 0 to 2.
				Defaults to None.
			top_p (Optional[float]): Top-p sampling value from 0 to 1.
				Defaults to None.
			frequency (Optional[float]): Compatibility frequency penalty.
				Must be zero or None. Defaults to 0.0.
			presence (Optional[float]): Compatibility presence penalty.
				Must be zero or None. Defaults to 0.0.
			max_tokens (Optional[int]): Nonnegative output-token limit.
				Defaults to zero. Zero or None omits the parameter.
			stops (Optional[List[str]]): Nonempty literal stop strings.
				Defaults to None.
			instruct (Optional[str]): System instructions.
				Defaults to an empty string.

		Returns:
			str: Google Search-grounded response.

		Raises:
			Error: Raised when grounded generation fails.
		"""
		try:
			return self.execute_grounded_interaction( prompt=prompt, model=model,
				tool_type='google_search', temperature=temperature, top_p=top_p,
				frequency=frequency, presence=presence, max_tokens=max_tokens, stops=stops,
				instruct=instruct )
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Files'
			exception.method = 'web_search( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception

	def search_maps( self, prompt: str, model: str='gemini-3.6-flash',
		temperature: Optional[ float ]=None, top_p: Optional[ float ]=None,
		frequency: Optional[ float ]=0.0, presence: Optional[ float ]=0.0,
		max_tokens: Optional[ int ]=0, stops: Optional[ List[ str ] ]=None,
		instruct: Optional[ str ]='' ) -> str:
		"""Generate a Google Maps-grounded response.

		Purpose:
			Executes the grounded-interaction workflow using
			Google Maps as the grounding tool.

		Args:
			prompt (str): Nonempty geographic question or instruction.
			model (str): Gemini model identifier.
				Defaults to 'gemini-3.6-flash'.
			temperature (Optional[float]): Sampling temperature from 0 to 2.
				Defaults to None.
			top_p (Optional[float]): Top-p sampling value from 0 to 1.
				Defaults to None.
			frequency (Optional[float]): Compatibility frequency penalty.
				Must be zero or None. Defaults to 0.0.
			presence (Optional[float]): Compatibility presence penalty.
				Must be zero or None. Defaults to 0.0.
			max_tokens (Optional[int]): Nonnegative output-token limit.
				Defaults to zero. Zero or None omits the parameter.
			stops (Optional[List[str]]): Nonempty literal stop strings.
				Defaults to None.
			instruct (Optional[str]): System instructions.
				Defaults to an empty string.

		Returns:
			str: Google Maps-grounded response.

		Raises:
			Error: Raised when grounded generation fails.
		"""
		try:
			return self.execute_grounded_interaction( prompt=prompt, model=model,
				tool_type='google_maps', temperature=temperature, top_p=top_p, frequency=frequency,
				presence=presence, max_tokens=max_tokens, stops=stops, instruct=instruct )
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Files'
			exception.method = 'search_maps( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception

	def delete( self, file_id: str ) -> bool:
		"""Delete a Gemini file resource.

		Purpose:
			Deletes the specified uploaded Gemini file using its
			provider resource name and updates the cached listing.

		Args:
			file_id (str): Gemini resource name in files/{id} format.

		Returns:
			bool: True following successful resource deletion.

		Raises:
			Error: Raised when the resource name is invalid
				or the provider deletion fails.
		"""
		try:
			throw_if( 'file_id', file_id )
			if not re.fullmatch( r'files/[A-Za-z0-9_-]+', file_id ):
				raise ValueError( 'Invalid Gemini file resource name.' )

			self.file_id = file_id
			self.response = None
			self.create_client( )

			self.response = self.client.files.delete( name=self.file_id )

			if self.file_id in self.files:
				self.files.remove( self.file_id )

			return True
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'Files'
			exception.method = 'delete( self, **args ) -> bool'
			Logger( ).write( exception )
			raise exception



class FileSearch( Gemini ):
	"""Gemini File Search Store wrapper.

	Purpose:
		Manages Gemini File Search Store resources used by retrieval-augmented
		generation workflows. Supports store creation, retrieval, listing,
		deletion, document indexing, and collection mapping.

	Attributes:
		client (Optional[genai.Client]): Active Google Gen AI client.
		response (Optional[Any]): Most recent provider response.
		store_id (Optional[str]): Active File Search Store resource name.
		store_name (Optional[str]): Active File Search Store display name.
		collections (Dict[str, str]): Display-name to resource-name mapping.
		stores (List[FileSearchStore]): Cached File Search Store resources.
		file_path (Optional[str]): Local document path used for indexing.
		display_name (Optional[str]): Display name of the indexed document.
		operation (Optional[types.UploadToFileSearchStoreOperation]):
			Most recent document-indexing operation.
		force (bool): Whether store deletion includes contained documents.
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
			Initializes local resource identifiers, collection mappings,
			document attributes, indexing state, and response placeholders
			without creating a provider client or executing a request.

		Returns:
			None: Initializes the instance attributes.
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
			Initializes the Gemini Developer API client using
			the credential assigned by the inherited constructor.

		Returns:
			genai.Client: Configured Gemini Developer API client.

		Raises:
			Error: Raised when client initialization fails.
		"""
		try:
			self.client = genai.Client( vertexai=False,
				api_key=self.api_key )

			return self.client
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'FileSearch'
			exception.method = 'create_client( self ) -> genai.Client'
			Logger( ).write( exception )
			raise exception

	def refresh_collections( self ) -> Dict[ str, str ]:
		"""Refresh the File Search Store collection mapping.

		Purpose:
			Retrieves available File Search Stores through the SDK
			pagination iterator and rebuilds the display-name mapping.

			Stores with duplicate display names are distinguished
			using their provider resource names.

		Returns:
			Dict[str, str]: Display-name to resource-name mapping.

		Raises:
			Error: Raised when the provider listing fails.
		"""
		try:
			if self.client is None:
				self.create_client( )

			stores = list( self.client.file_search_stores.list( ) )
			collections = { }
			for store in stores:
				if not store.name:
					continue

				label = store.display_name or store.name

				while label in collections:
					label = f'{label} ({store.name})'

				collections[ label ] = store.name

			self.stores = stores
			self.collections = collections
			return self.collections
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'FileSearch'
			exception.method = 'refresh_collections( self ) -> Dict[ str, str ]'
			Logger( ).write( exception )
			raise exception

	def create( self, name: str ) -> FileSearchStore:
		"""Create a File Search Store.

		Purpose:
			Creates a Gemini File Search Store using the supplied
			display name and refreshes the local collection mapping.

		Args:
			name (str): Nonempty File Search Store display name.

		Returns:
			FileSearchStore: Created Gemini File Search Store resource.

		Raises:
			Error: Raised when the display name is invalid, store creation
				fails, or the collection mapping cannot be refreshed.
		"""
		try:
			throw_if( 'name', name )
			self.store_name = name
			self.response = None
			self.create_client( )
			self.response = self.client.file_search_stores.create(
				config={ 'display_name': self.store_name } )

			self.store_id = self.response.name
			self.refresh_collections( )
			return self.response
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'FileSearch'
			exception.method = 'create( self, **args ) -> FileSearchStore'
			Logger( ).write( exception )
			raise exception

	def retrieve( self, store_id: str ) -> FileSearchStore:
		"""Retrieve a File Search Store.

		Purpose:
			Retrieves metadata for the specified File Search Store
			without modifying its documents or configuration.

		Args:
			store_id (str): Gemini File Search Store resource name
				in fileSearchStores/{id} format.

		Returns:
			FileSearchStore: Retrieved Gemini File Search Store resource.

		Raises:
			Error: Raised when the resource identifier is invalid
				or the provider retrieval fails.
		"""
		try:
			throw_if( 'store_id', store_id )
			if not re.fullmatch( r'fileSearchStores/[a-z0-9-]{1,40}', store_id ):
				raise ValueError( 'Invalid File Search Store resource name.' )

			self.store_id = store_id
			self.response = None
			self.create_client( )
			self.response = self.client.file_search_stores.get( name=self.store_id )
			return self.response
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'FileSearch'
			exception.method = 'retrieve( self, **args ) -> FileSearchStore'
			Logger( ).write( exception )
			raise exception

	def list( self ) -> List[ FileSearchStore ]:
		"""List available File Search Stores.

		Purpose:
			Refreshes the local collection mapping and returns
			the available Gemini File Search Store resources.

		Returns:
			List[FileSearchStore]: Available File Search Store resources.

		Raises:
			Error: Raised when the provider listing fails.
		"""
		try:
			self.refresh_collections( )
			return self.stores.copy( )
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'FileSearch'
			exception.method = 'list( self ) -> List[ FileSearchStore ]'
			Logger( ).write( exception )
			raise exception

	def upload( self, path: str, store_id: str, name: str='' ) -> str:
		"""Upload and index a local document.

		Purpose:
			Uploads a local document directly into the selected
			File Search Store and polls the indexing operation
			until processing completes or the polling deadline expires.

		Args:
			path (str): Nonempty path to an existing local file.
			store_id (str): Gemini File Search Store resource name
				in fileSearchStores/{id} format.
			name (str): Optional document display name.
				Defaults to an empty string, which selects
				the local filename.

		Returns:
			str: Provider resource name of the indexed document.

		Raises:
			Error: Raised when argument validation, file upload,
				document indexing, or response extraction fails.
				Also raised when indexing exceeds the polling deadline.
		"""
		try:
			throw_if( 'path', path )
			throw_if( 'store_id', store_id )
			if not re.fullmatch( r'fileSearchStores/[a-z0-9-]{1,40}', store_id ):
				raise ValueError( 'Invalid File Search Store resource name.' )

			if not Path( path ).is_file( ):
				raise ValueError( 'path must identify an existing local file.' )

			if not isinstance( name, str ) or name.isspace( ):
				raise ValueError( 'name must be an empty or nonblank string.' )

			self.file_path = path
			self.store_id = store_id
			self.display_name = name or Path( self.file_path ).name
			self.response = None
			self.operation = None
			self.create_client( )
			self.operation = self.client.file_search_stores.upload_to_file_search_store(
				file_search_store_name=self.store_id, file=self.file_path,
				config={ 'display_name': self.display_name } )

			deadline = time.monotonic( ) + 300
			while not self.operation.done:
				if time.monotonic( ) >= deadline:
					raise TimeoutError(
						f'Indexing still pending: {self.operation.name}' )

				time.sleep( 2 )
				self.operation = self.client.operations.get( self.operation )

			if self.operation.error:
				raise RuntimeError( self.operation.error )

			self.response = self.operation.response
			if self.response is None or not self.response.document_name:
				raise ValueError( 'Gemini returned no indexed document name.' )

			return self.response.document_name
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'FileSearch'
			exception.method = 'upload( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception

	def delete( self, store_id: str, force: bool=True ) -> bool:
		"""Delete a File Search Store.

		Purpose:
			Deletes the specified File Search Store using its provider
			resource name and refreshes the local collection mapping.

		Args:
			store_id (str): Gemini File Search Store resource name
				in fileSearchStores/{id} format.
			force (bool): Whether to delete documents contained in
				the store. Defaults to True. False requires the
				store to be empty before deletion.

		Returns:
			bool: True following successful deletion and collection refresh.

		Raises:
			Error: Raised when argument validation, store deletion,
				or collection refresh fails.
		"""
		try:
			throw_if( 'store_id', store_id )
			if not re.fullmatch( r'fileSearchStores/[a-z0-9-]{1,40}', store_id ):
				raise ValueError( 'Invalid File Search Store resource name.' )

			if type( force ) is not bool:
				raise TypeError( 'force must be a Boolean value.' )

			self.store_id = store_id
			self.force = force
			self.response = None
			self.create_client( )
			self.response = self.client.file_search_stores.delete( name=self.store_id,
				config={ 'force': self.force } )
			self.refresh_collections( )
			return True
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'FileSearch'
			exception.method = 'delete( self, **args ) -> bool'
			Logger( ).write( exception )
			raise exception



class CloudBuckets( Gemini ):
	"""Google Cloud Storage bucket wrapper.

	Purpose:
		Manages Google Cloud Storage buckets and objects, maintains
		document and collection mappings, and executes Google Search
		and Google Maps grounded requests through the Gemini
		Interactions API.

	Attributes:
		project_id (Optional[str]): Google Cloud project identifier.
		bucket_name (Optional[str]): Active storage bucket name.
		object_name (Optional[str]): Active storage object name.
		file_path (Optional[str]): Active local file path.
		file_ids (List[str]): Cached file identifiers.
		store_ids (List[str]): Cached store identifiers.
		client (Optional[storage.Client]): Active Cloud Storage client.
		bucket (Optional[storage.Bucket]): Selected storage bucket.
		response (Optional[Any]): Latest storage or Interactions response.
		interaction (Optional[interactions.Interaction]): Latest Interaction.
		collections (Dict[str, str]): Named bucket and prefix mappings.
		listed_documents (Dict[str, Optional[str]]): Object names and
			identifiers returned by the most recent bucket listing.
		documents (Dict[str, str]): Named document mappings.
		blob (Optional[Blob]): Selected storage object.
		blobs (List[Blob]): Objects returned by the latest bucket listing.
		genai_client (Optional[genai.Client]): Gemini Developer API client.
		generation_config (Dict[str, Any]): Interactions generation settings.
		output_text (str): Latest generated response text.
		request (Dict[str, Any]): Prepared Interactions request.
		tool_type (str): Selected grounding tool.
		http_options (HttpOptions): Gemini client API version configuration.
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
	tool_type: str
	http_options: HttpOptions

	def __init__( self ) -> None:
		"""Initialize the Google Cloud Storage wrapper.

		Purpose:
			Initializes provider configuration, bucket and object
			attributes, document mappings, generation settings, and
			response state without creating provider clients or
			executing network requests.

		Returns:
			None: Initializes the instance attributes.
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
		self.collections = { 'Federal Financial Data': 'jeni-financial/data',
			'Federal Financial Regulations': 'jeni-financial/regulations',
			'DoW Financial Data': 'jeni-dow/budget/data',
			'DoW Financial Regulations': 'jeni-dow/budget/regulations',
			'DoA Financial Data': 'jenni-doa/Financial Data', }
		self.listed_documents = { }
		self.documents = { 'Account_Balances.csv': 'file-U6wFeRGSeg38Db5uJzo5sj',
			'SF133.csv': 'file-32s641QK1Xb5QUatY3zfWF',
			'Authority.csv': 'file-Qi2rw2QsdxKBX1iiaQxY3m',
			'Outlays.csv': 'file-GHEwSWR7ezMvHrQ3X648wn', }
		self.blob = None
		self.blobs = [ ]
		self.genai_client = None
		self.generation_config = { }
		self.output_text = ''
		self.request = { }
		self.tool_type = ''
		self.api_version = 'v1beta'
		self.http_options = types.HttpOptions( api_version=self.api_version )

	@property
	def model_options( self ) -> List[ str ]:
		"""Return configured grounded-generation models.

		Purpose:
			Provides the Gemini model identifiers exposed by
			the Google Cloud Buckets interface.

		Returns:
			List[str]: Available Gemini model identifiers.
		"""
		return [ 'gemini-3.6-flash', 'gemini-3.1-pro-preview',
			'gemini-3.5-flash-lite', 'gemini-2.5-flash-lite', ]

	@property
	def media_options( self ) -> List[ str ]:
		"""Return configured media-resolution options.

		Purpose:
			Preserves the media-resolution selections consumed
			by the existing application interface.

		Returns:
			List[str]: Available media-resolution values.
		"""
		return [ 'media_resolution_high', 'media_resolution_medium', 'media_resolution_low', ]

	def create_storage_client( self ) -> storage.Client:
		"""Create the Google Cloud Storage client.

		Purpose:
			Initializes the Cloud Storage client using the configured
			project identifier and Google Application Default Credentials.

		Returns:
			storage.Client: Configured Google Cloud Storage client.

		Raises:
			Error: Raised when client initialization fails.
		"""
		try:
			self.client = storage.Client( project=self.project_id )
			return self.client
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'CloudBuckets'
			exception.method = 'create_storage_client( self ) -> storage.Client'
			Logger( ).write( exception )
			raise exception

	def create_bucket( self, bucket: str ) -> storage.Bucket:
		"""Create a Google Cloud Storage bucket.

		Purpose:
			Creates a storage bucket in the configured Google Cloud
			project and returns its provider resource.

		Args:
			bucket (str): Nonempty Cloud Storage bucket name
				without an object prefix.

		Returns:
			storage.Bucket: Created Google Cloud Storage bucket.

		Raises:
			Error: Raised when the bucket name is invalid
				or the provider creation operation fails.
		"""
		try:
			throw_if( 'bucket', bucket )
			if not re.fullmatch( r'[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]', bucket ) or any(
				not part or len( part ) > 63 for part in bucket.split( '.' ) ):
				raise ValueError( 'Invalid Cloud Storage bucket name.' )

			self.bucket_name = bucket
			self.bucket = None
			self.response = None
			self.create_storage_client( )
			self.bucket = self.client.create_bucket( self.bucket_name )
			self.response = self.bucket
			return self.bucket
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'CloudBuckets'
			exception.method = 'create_bucket( self, **args ) -> storage.Bucket'
			Logger( ).write( exception )
			raise exception

	def retrieve_bucket( self, bucket: str ) -> storage.Bucket:
		"""Retrieve an existing Cloud Storage bucket.

		Purpose:
			Retrieves bucket metadata without modifying the
			bucket or its contained objects.

		Args:
			bucket (str): Nonempty Cloud Storage bucket name
				without an object prefix.

		Returns:
			storage.Bucket: Retrieved Google Cloud Storage bucket.

		Raises:
			Error: Raised when the bucket name is invalid
				or the provider retrieval operation fails.
		"""
		try:
			throw_if( 'bucket', bucket )
			if not re.fullmatch( r'[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]', bucket ) or any(
				not part or len( part ) > 63 for part in bucket.split( '.' ) ):
				raise ValueError( 'Invalid Cloud Storage bucket name.' )

			self.bucket_name = bucket
			self.bucket = None
			self.response = None
			self.create_storage_client( )
			self.bucket = self.client.get_bucket( self.bucket_name )
			self.response = self.bucket
			return self.bucket
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'CloudBuckets'
			exception.method = 'retrieve_bucket( self, **args ) -> storage.Bucket'
			Logger( ).write( exception )
			raise exception

	def delete_bucket( self, bucket: str ) -> bool:
		"""Delete an empty Cloud Storage bucket.

		Purpose:
			Deletes the specified storage bucket without recursively
			deleting its contained objects. The provider rejects the
			operation when the bucket is not empty.

		Args:
			bucket (str): Nonempty Cloud Storage bucket name
				without an object prefix.

		Returns:
			bool: True following successful bucket deletion.

		Raises:
			Error: Raised when the bucket name is invalid,
				the bucket is not empty, or deletion fails.
		"""
		try:
			throw_if( 'bucket', bucket )
			if not re.fullmatch( r'[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]', bucket ) or any(
				not part or len( part ) > 63 for part in bucket.split( '.' ) ):
				raise ValueError( 'Invalid Cloud Storage bucket name.' )

			self.bucket_name = bucket
			self.response = None
			self.create_storage_client( )
			self.bucket = self.client.bucket( self.bucket_name )
			self.response = self.bucket.delete( force=False )
			self.bucket = None
			self.blob = None
			self.blobs = [ ]
			self.listed_documents = { }
			return True
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'CloudBuckets'
			exception.method = 'delete_bucket( self, **args ) -> bool'
			Logger( ).write( exception )
			raise exception

	def list_buckets( self ) -> List[ str ]:
		"""List accessible Google Cloud Storage buckets.

		Purpose:
			Retrieves accessible bucket names from the configured
			Google Cloud project using the SDK pagination iterator.

		Returns:
			List[str]: Accessible Cloud Storage bucket names.

		Raises:
			Error: Raised when the provider listing fails.
		"""
		try:
			self.response = None
			self.create_storage_client( )
			self.response = [ bucket.name for bucket in self.client.list_buckets( ) ]
			return self.response
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'CloudBuckets'
			exception.method = 'list_buckets( self ) -> List[ str ]'
			Logger( ).write( exception )
			raise exception

	def create( self, bucket: str, name: str ) -> Blob:
		"""Create an empty Cloud Storage object.

		Purpose:
			Creates an empty object in the selected storage bucket.
			An existing object with the same name is replaced.

		Args:
			bucket (str): Nonempty Cloud Storage bucket name.
			name (str): Nonempty storage object name.

		Returns:
			Blob: Created Cloud Storage object.

		Raises:
			Error: Raised when an argument is invalid
				or object creation fails.
		"""
		try:
			throw_if( 'bucket', bucket )
			throw_if( 'name', name )
			if not re.fullmatch( r'[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]', bucket ) or any(
				not part or len( part ) > 63 for part in bucket.split( '.' ) ):
				raise ValueError( 'Invalid Cloud Storage bucket name.' )

			self.bucket_name = bucket
			self.object_name = name
			self.response = None
			self.create_storage_client( )
			self.bucket = self.client.bucket( self.bucket_name )
			self.blob = self.bucket.blob( self.object_name )
			self.blob.upload_from_string( b'' )
			self.response = self.blob
			return self.blob
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'CloudBuckets'
			exception.method = 'create( self, **args ) -> Blob'
			Logger( ).write( exception )
			raise exception

	def upload( self, path: str, bucket: str, name: Optional[ str ]='' ) -> Blob:
		"""Upload a local file to Cloud Storage.

		Purpose:
			Uploads the specified local file to the selected bucket
			and returns its Cloud Storage object reference.

			An existing object with the same name is replaced.

		Args:
			path (str): Nonempty local source file path.
			bucket (str): Nonempty Cloud Storage bucket name.
			name (Optional[str]): Destination object name.
				Defaults to an empty string. None or an empty string
				selects the local filename.

		Returns:
			Blob: Uploaded Cloud Storage object.

		Raises:
			Error: Raised when an argument is invalid,
				the local file cannot be read, or upload fails.
		"""
		try:
			throw_if( 'path', path )
			throw_if( 'bucket', bucket )
			if not re.fullmatch( r'[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]', bucket ) or any(
				not part or len( part ) > 63 for part in bucket.split( '.' ) ):
				raise ValueError( 'Invalid Cloud Storage bucket name.' )

			if name is not None and (
				not isinstance( name, str ) or name.isspace( ) ):
				raise ValueError( 'name must be an empty or nonblank string.' )

			self.file_path = path
			self.bucket_name = bucket
			self.object_name = name or Path( self.file_path ).name
			self.response = None
			self.create_storage_client( )
			self.bucket = self.client.bucket( self.bucket_name )
			self.blob = self.bucket.blob( self.object_name )
			self.blob.upload_from_filename( self.file_path )
			self.response = self.blob
			return self.blob
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'CloudBuckets'
			exception.method = 'upload( self, **args ) -> Blob'
			Logger( ).write( exception )
			raise exception

	def retrieve( self, bucket: str, name: str ) -> Optional[ Blob ]:
		"""Retrieve Cloud Storage object metadata.

		Purpose:
			Retrieves metadata for the specified object without
			downloading or modifying its contents.

		Args:
			bucket (str): Nonempty Cloud Storage bucket name.
			name (str): Nonempty storage object name.

		Returns:
			Optional[Blob]: Retrieved storage object, or None
				when the object does not exist.

		Raises:
			Error: Raised when an argument is invalid
				or the provider retrieval operation fails.
		"""
		try:
			throw_if( 'bucket', bucket )
			throw_if( 'name', name )
			if not re.fullmatch( r'[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]', bucket ) or any(
				not part or len( part ) > 63 for part in bucket.split( '.' ) ):
				raise ValueError( 'Invalid Cloud Storage bucket name.' )

			self.bucket_name = bucket
			self.object_name = name
			self.blob = None
			self.response = None
			self.create_storage_client( )
			self.bucket = self.client.bucket( self.bucket_name )
			self.blob = self.bucket.get_blob( self.object_name )
			self.response = self.blob
			return self.blob
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'CloudBuckets'
			exception.method = 'retrieve( self, **args ) -> Optional[ Blob ]'
			Logger( ).write( exception )
			raise exception

	def list( self, bucket: str ) -> List[ Blob ]:
		"""List objects in a Cloud Storage bucket.

		Purpose:
			Retrieves storage objects through the SDK pagination
			iterator and constructs an object-name to resource-ID
			mapping from the returned metadata.

		Args:
			bucket (str): Nonempty Cloud Storage bucket name
				without an object prefix.

		Returns:
			List[Blob]: Objects contained in the selected bucket.

		Raises:
			Error: Raised when the bucket name is invalid
				or the provider listing fails.
		"""
		try:
			throw_if( 'bucket', bucket )
			if not re.fullmatch( r'[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]', bucket ) or any(
				not part or len( part ) > 63 for part in bucket.split( '.' ) ):
				raise ValueError( 'Invalid Cloud Storage bucket name.' )

			self.bucket_name = bucket
			self.response = None
			self.blobs = [ ]
			self.listed_documents = { }
			self.create_storage_client( )
			self.bucket = self.client.bucket( self.bucket_name )
			self.blobs = list( self.bucket.list_blobs( ) )
			self.listed_documents = { blob.name: blob.id for blob in self.blobs }
			self.response = self.blobs
			return self.blobs
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'CloudBuckets'
			exception.method = 'list( self, **args ) -> List[ Blob ]'
			Logger( ).write( exception )
			raise exception

	def execute_grounded_interaction( self, prompt: str, model: str, tool_type: str,
		temperature: Optional[ float ]=None, top_p: Optional[ float ]=None,
		frequency: Optional[ float ]=0.0, presence: Optional[ float ]=0.0,
		max_tokens: Optional[ int ]=0, stops: Optional[ List[ str ] ]=None,
		instruct: Optional[ str ]='' ) -> str:
		"""Execute a grounded Gemini Interaction.

		Purpose:
			Constructs generation settings and submits a stateless
			text-generation request using Google Search or Google Maps
			as the grounding tool.

		Args:
			prompt (str): Nonempty user question or instruction.
			model (str): Configured Gemini model identifier.
			tool_type (str): Grounding tool identifier.
				Accepted values are google_search and google_maps.
			temperature (Optional[float]): Sampling temperature from 0 to 2.
				Defaults to None, which omits the provider parameter.
			top_p (Optional[float]): Top-p sampling value from 0 to 1.
				Defaults to None, which omits the provider parameter.
			frequency (Optional[float]): Frequency penalty compatibility
				parameter. Must be zero or None. Defaults to 0.0.
			presence (Optional[float]): Presence penalty compatibility
				parameter. Must be zero or None. Defaults to 0.0.
			max_tokens (Optional[int]): Nonnegative output-token limit.
				Defaults to zero. Zero or None omits the provider parameter.
			stops (Optional[List[str]]): Nonempty literal stop strings.
				Defaults to None. Whitespace-only strings are permitted.
			instruct (Optional[str]): System instructions.
				Defaults to an empty string.

		Returns:
			str: Generated grounded response text.

		Raises:
			Error: Raised when argument validation, request construction,
				provider execution, or response extraction fails.
		"""
		try:
			throw_if( 'prompt', prompt )
			throw_if( 'model', model )
			throw_if( 'tool_type', tool_type )
			if model not in self.model_options:
				raise ValueError( f'Unsupported Gemini model: {model}' )

			if tool_type not in ( 'google_search', 'google_maps' ):
				raise ValueError( f'Unsupported grounding tool: {tool_type}' )

			if temperature is not None and (
				type( temperature ) not in ( int, float )
				or not 0 <= temperature <= 2 ):
				raise ValueError( 'temperature must be between 0 and 2.' )

			if top_p is not None and (
				type( top_p ) not in ( int, float )
				or not 0 <= top_p <= 1 ):
				raise ValueError( 'top_p must be between 0 and 1.' )

			if frequency is not None and (
				type( frequency ) not in ( int, float ) or frequency != 0 ):
				raise ValueError( 'frequency must be zero or None.' )

			if presence is not None and (
				type( presence ) not in ( int, float ) or presence != 0 ):
				raise ValueError( 'presence must be zero or None.' )

			if max_tokens is not None and (
				type( max_tokens ) is not int or max_tokens < 0 ):
				raise ValueError( 'max_tokens must be a nonnegative integer.' )

			if stops is not None and (
				not isinstance( stops, list )
				or any( not isinstance( item, str ) or not item for item in stops ) ):
				raise ValueError( 'Expected nonempty stop strings.' )

			if instruct is not None and not isinstance( instruct, str ):
				raise TypeError( 'instruct must be a string.' )

			self.prompt = prompt
			self.model = model
			self.tool_type = tool_type
			self.temperature = temperature
			self.top_p = top_p
			self.frequency_penalty = frequency
			self.presence_penalty = presence
			self.max_tokens = max_tokens
			self.stops = stops.copy( ) if stops is not None else [ ]
			self.instructions = instruct
			self.response = None
			self.interaction = None
			self.content_response = None
			self.output_text = ''
			self.request = { }
			self.generation_config = { }
			if self.temperature is not None:
				self.generation_config[ 'temperature' ] = self.temperature

			if self.top_p is not None:
				self.generation_config[ 'top_p' ] = self.top_p

			if self.max_tokens:
				self.generation_config[ 'max_output_tokens' ] = self.max_tokens

			if self.stops:
				self.generation_config[ 'stop_sequences' ] = self.stops

			self.genai_client = genai.Client( vertexai=False,
				api_key=self.api_key, http_options=self.http_options )

			self.request = { 'model': self.model, 'input': self.prompt,
				'tools': [ { 'type': self.tool_type }, ], 'response_format': { 'type': 'text' },
				'store': False, }

			if self.instructions:
				self.request[ 'system_instruction' ] = self.instructions

			if self.generation_config:
				self.request[ 'generation_config' ] = self.generation_config

			self.interaction = self.genai_client.interactions.create( **self.request )
			self.response = self.interaction
			self.content_response = self.interaction
			output_text = self.interaction.output_text

			if not output_text or output_text.isspace( ):
				raise ValueError( 'Gemini returned an empty grounded response.' )

			self.output_text = output_text
			return self.output_text
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'CloudBuckets'
			exception.method = 'execute_grounded_interaction( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception

	def web_search( self, prompt: str, model: str='gemini-3.5-flash-lite',
		temperature: Optional[ float ]=None, top_p: Optional[ float ]=None,
		frequency: Optional[ float ]=0.0, presence: Optional[ float ]=0.0,
		max_tokens: Optional[ int ]=0, stops: Optional[ List[ str ] ]=None,
		instruct: Optional[ str ]='' ) -> str:
		"""Generate a Google Search-grounded response.

		Purpose:
			Executes the grounded-interaction workflow using
			Google Search as the grounding tool.

		Args:
			prompt (str): Nonempty user question or instruction.
			model (str): Configured Gemini model identifier.
				Defaults to 'gemini-3.5-flash-lite'.
			temperature (Optional[float]): Sampling temperature from 0 to 2.
				Defaults to None, which omits the provider parameter.
			top_p (Optional[float]): Top-p sampling value from 0 to 1.
				Defaults to None, which omits the provider parameter.
			frequency (Optional[float]): Frequency penalty compatibility
				parameter. Must be zero or None. Defaults to 0.0.
			presence (Optional[float]): Presence penalty compatibility
				parameter. Must be zero or None. Defaults to 0.0.
			max_tokens (Optional[int]): Nonnegative output-token limit.
				Defaults to zero. Zero or None omits the provider parameter.
			stops (Optional[List[str]]): Nonempty literal stop strings.
				Defaults to None.
			instruct (Optional[str]): System instructions.
				Defaults to an empty string.

		Returns:
			str: Google Search-grounded response text.

		Raises:
			Error: Raised when argument validation or grounded
				generation fails.
		"""
		try:
			return self.execute_grounded_interaction( prompt=prompt, model=model,
				tool_type='google_search', temperature=temperature, top_p=top_p,
				frequency=frequency, presence=presence, max_tokens=max_tokens, stops=stops,
				instruct=instruct )
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'CloudBuckets'
			exception.method = 'web_search( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception

	def search_maps( self, prompt: str, model: str='gemini-3.5-flash-lite',
		temperature: Optional[ float ]=None, top_p: Optional[ float ]=None,
		frequency: Optional[ float ]=0.0, presence: Optional[ float ]=0.0,
		max_tokens: Optional[ int ]=0, stops: Optional[ List[ str ] ]=None,
		instruct: Optional[ str ]='' ) -> str:
		"""Generate a Google Maps-grounded response.

		Purpose:
			Executes the grounded-interaction workflow using
			Google Maps as the grounding tool.

		Args:
			prompt (str): Nonempty geographic question or instruction.
			model (str): Configured Gemini model identifier.
				Defaults to 'gemini-3.5-flash-lite'.
			temperature (Optional[float]): Sampling temperature from 0 to 2.
				Defaults to None, which omits the provider parameter.
			top_p (Optional[float]): Top-p sampling value from 0 to 1.
				Defaults to None, which omits the provider parameter.
			frequency (Optional[float]): Frequency penalty compatibility
				parameter. Must be zero or None. Defaults to 0.0.
			presence (Optional[float]): Presence penalty compatibility
				parameter. Must be zero or None. Defaults to 0.0.
			max_tokens (Optional[int]): Nonnegative output-token limit.
				Defaults to zero. Zero or None omits the provider parameter.
			stops (Optional[List[str]]): Nonempty literal stop strings.
				Defaults to None.
			instruct (Optional[str]): System instructions.
				Defaults to an empty string.

		Returns:
			str: Google Maps-grounded response text.

		Raises:
			Error: Raised when argument validation or grounded
				generation fails.
		"""
		try:
			return self.execute_grounded_interaction( prompt=prompt, model=model,
				tool_type='google_maps', temperature=temperature, top_p=top_p, frequency=frequency,
				presence=presence, max_tokens=max_tokens, stops=stops, instruct=instruct )
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'CloudBuckets'
			exception.method = 'search_maps( self, **args ) -> str'
			Logger( ).write( exception )
			raise exception

	def delete( self, bucket: str, name: str ) -> bool:
		"""Delete a Cloud Storage object.

		Purpose:
			Deletes the specified object from the selected bucket
			without deleting the bucket or unrelated objects.

		Args:
			bucket (str): Nonempty Cloud Storage bucket name.
			name (str): Nonempty storage object name.

		Returns:
			bool: True following successful object deletion.

		Raises:
			Error: Raised when an argument is invalid
				or the provider deletion operation fails.
		"""
		try:
			throw_if( 'bucket', bucket )
			throw_if( 'name', name )
			if not re.fullmatch( r'[a-z0-9][a-z0-9._-]{1,220}[a-z0-9]', bucket ) or any(
				not part or len( part ) > 63 for part in bucket.split( '.' ) ):
				raise ValueError( 'Invalid Cloud Storage bucket name.' )

			self.bucket_name = bucket
			self.object_name = name
			self.response = None
			self.create_storage_client( )
			self.bucket = self.client.bucket( self.bucket_name )
			self.blob = self.bucket.blob( self.object_name )
			self.response = self.blob.delete( )
			self.blob = None
			return True
		except Exception as e:
			exception = Error( e )
			exception.module = 'gemini'
			exception.cause = 'CloudBuckets'
			exception.method = 'delete( self, **args ) -> bool'
			Logger( ).write( exception )
			raise exception


