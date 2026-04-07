"""Base classes for custom tokenizer backends."""

from .utils import logging
from .bfa.manager import BFAManager

logger = logging.get_logger(__name__)
logger.setLevel(logging.ERROR)


class EncodingFastCustomBase:
    """Base class for custom encoding implementations."""

    def __init__(self, ids, tokens, attention_mask=None, type_ids=None, special_tokens_mask=None):
        self._ids = ids
        self._tokens = tokens
        self._attention_mask = attention_mask if attention_mask is not None else [1] * len(ids)
        self._type_ids = type_ids if type_ids is not None else [0] * len(ids)
        self._special_tokens_mask = special_tokens_mask if special_tokens_mask is not None else [0] * len(ids)
        self._n_sequences = 1
        self._overflowing = None
        self._sequence_ids = [0] * len(ids)  # All tokens belong to first sequence
        self._word_ids = [None] * len(ids)  # Word boundaries not tracked by default

    @property
    def ids(self):
        """The list of encoded ids"""
        return self._ids

    @property
    def tokens(self):
        """The list of encoded tokens"""
        return self._tokens

    @property
    def attention_mask(self):
        """The attention mask"""
        return self._attention_mask

    @property
    def type_ids(self):
        """The type ids (token type ids)"""
        return self._type_ids

    @property
    def special_tokens_mask(self):
        """The special tokens mask"""
        return self._special_tokens_mask

    @property
    def n_sequences(self):
        """The number of sequences represented"""
        return self._n_sequences

    @property
    def sequence_ids(self):
        """The sequence indices for each token"""
        return self._sequence_ids

    @property
    def word_ids(self):
        """The word indices for each token"""
        return self._word_ids

    @property
    def offsets(self):
        """The offsets for each token"""
        return [(0, 0)] * len(self._ids)  # Default implementation doesn't track offsets

    @property
    def overflowing(self):
        """The overflowing encodings if any"""
        return self._overflowing

    def pad(self, length, direction="right", pad_id=0, pad_type_id=0, pad_token="[PAD]"):
        """Pad the encoding to the given length"""
        logger.warning("Padding is not supported by this backend")
        return self

    def truncate(self, max_length, stride=0, direction="right"):
        """Truncate the encoding to the given length"""
        logger.warning("Truncation is not supported by this backend")
        return self

    def merge(self, encoding, growing_offsets=True):
        """Merge with another encoding"""
        logger.warning("Merging encodings is not supported by this backend")
        return self

    def char_to_token(self, char_pos, sequence_index=0):
        """Convert character position to token index"""
        logger.warning("Character to token mapping is not supported by this backend")
        return None

    def char_to_word(self, char_pos, sequence_index=0):
        """Convert character position to word index"""
        logger.warning("Character to word mapping is not supported by this backend")
        return None

    def token_to_chars(self, token_index):
        """Convert token index to character offsets"""
        logger.warning("Token to character mapping is not supported by this backend")
        return None

    def token_to_sequence(self, token_index):
        """Get the sequence index for a token"""
        if 0 <= token_index < len(self._ids):
            return self._sequence_ids[token_index]
        raise ValueError("token_index out of range")

    def token_to_word(self, token_index):
        """Convert token index to word index"""
        logger.warning("Token to word mapping is not supported by this backend")
        return None

    def word_to_chars(self, word_index, sequence_index=0):
        """Convert word index to character offsets"""
        logger.warning("Word to character mapping is not supported by this backend")
        return None

    def word_to_tokens(self, word_index, sequence_index=0):
        """Convert word index to token range"""
        logger.warning("Word to token mapping is not supported by this backend")
        return None

    def set_sequence_id(self, sequence_id):
        """Set the sequence id for all tokens"""
        self._sequence_ids = [sequence_id] * len(self._ids)

    @property
    def words(self):
        """Deprecated - use word_ids instead"""
        return self.word_ids


class TokenizerFastCustomBase:
    """Base class for custom tokenizer implementations."""

    def __init__(self, bfa_so_pattern, **kwargs):
        self._encode_special_tokens = True
        self.bfa = BFAManager(bfa_so_pattern)

    def add_special_tokens(self, tokens):
        """
        Add the given special tokens to the Tokenizer.

        If these tokens are already part of the vocabulary, it just let the Tokenizer know about
        them. If they don't exist, the Tokenizer creates them, giving them a new id.

        These special tokens will never be processed by the model (ie won't be split into
        multiple tokens), and they can be removed from the output when decoding.

        Args:
            tokens (A :obj:`List` of :class:`~tokenizers.AddedToken` or :obj:`str`):
                The list of special tokens we want to add to the vocabulary. Each token can either
                be a string or an instance of :class:`~tokenizers.AddedToken` for more
                customization.

        Returns:
            :obj:`int`: The number of tokens that were created in the vocabulary
        """
        logger.warning("Adding special tokens is not supported by this backend")
        return 0

    def add_tokens(self, tokens):
        """
        Add the given tokens to the vocabulary

        The given tokens are added only if they don't already exist in the vocabulary.
        Each token then gets a new attributed id.

        Args:
            tokens (A :obj:`List` of :class:`~tokenizers.AddedToken` or :obj:`str`):
                The list of tokens we want to add to the vocabulary. Each token can be either a
                string or an instance of :class:`~tokenizers.AddedToken` for more customization.

        Returns:
            :obj:`int`: The number of tokens that were created in the vocabulary
        """
        logger.warning("Adding tokens is not supported by this backend")
        return 0

    def decode(self, ids, skip_special_tokens=True):
        """
        Decode the given list of ids back to a string

        This is used to decode anything coming back from a Language Model

        Args:
            ids (A :obj:`List/Tuple` of :obj:`int`):
                The list of ids that we want to decode

            skip_special_tokens (:obj:`bool`, defaults to :obj:`True`):
                Whether the special tokens should be removed from the decoded string

        Returns:
            :obj:`str`: The decoded string
        """
        raise NotImplementedError("Subclasses must implement decode method")

    def decode_batch(self, sequences, skip_special_tokens=True):
        """
        Decode a batch of ids back to their corresponding string

        Args:
            sequences (:obj:`List` of :obj:`List[int]`):
                The batch of sequences we want to decode

            skip_special_tokens (:obj:`bool`, defaults to :obj:`True`):
                Whether the special tokens should be removed from the decoded strings

        Returns:
            :obj:`List[str]`: A list of decoded strings
        """
        return [self.decode(seq, skip_special_tokens=skip_special_tokens) for seq in sequences]

    @property
    def decoder(self):
        """The `optional` :class:`~tokenizers.decoders.Decoder` in use by the Tokenizer"""
        return None

    def enable_padding(self, direction="right", pad_id=0, pad_type_id=0, pad_token="[PAD]", length=None, pad_to_multiple_of=None):
        """
        Enable the padding

        Args:
            direction (:obj:`str`, `optional`, defaults to :obj:`right`):
                The direction in which to pad. Can be either ``right`` or ``left``

            pad_to_multiple_of (:obj:`int`, `optional`):
                If specified, the padding length should always snap to the next multiple of the
                given value. For example if we were going to pad witha length of 250 but
                ``pad_to_multiple_of=8`` then we will pad to 256.

            pad_id (:obj:`int`, defaults to 0):
                The id to be used when padding

            pad_type_id (:obj:`int`, defaults to 0):
                The type id to be used when padding

            pad_token (:obj:`str`, defaults to :obj:`[PAD]`):
                The pad token to be used when padding

            length (:obj:`int`, `optional`):
                If specified, the length at which to pad. If not specified we pad using the size of
                the longest sequence in a batch.
        """
        logger.warning("Padding configuration is not supported by this backend")

    def enable_truncation(self, max_length, stride=0, strategy="longest_first", direction="right"):
        """
        Enable truncation

        Args:
            max_length (:obj:`int`):
                The max length at which to truncate

            stride (:obj:`int`, `optional`):
                The length of the previous first sequence to be included in the overflowing
                sequence

            strategy (:obj:`str`, `optional`, defaults to :obj:`longest_first`):
                The strategy used to truncation. Can be one of ``longest_first``, ``only_first`` or
                ``only_second``.

            direction (:obj:`str`, defaults to :obj:`right`):
                Truncate direction
        """
        logger.warning("Truncation configuration is not supported by this backend")

    def encode(self, sequence, pair=None, is_pretokenized=False, add_special_tokens=False):
        """
        Encode the given sequence and pair. This method can process raw text sequences.

        Example:
            Here are some examples of the inputs that are accepted::

                encode("A single sequence")`
                encode("A sequence", "And its pair")`

        Args:
            sequence (:obj:`str`):
                The main input sequence we want to encode.
            pair (:obj:`str`, `optional`):
                An optional input sequence.
            is_pretokenized (:obj:`bool`, defaults to :obj:`False`):
                Whether the input is already pre-tokenized
            add_special_tokens (:obj:`bool`, defaults to :obj:`False`):
                Whether to add the special tokens

        Returns:
            :class:`~tokenizers.Encoding`: The encoded result
        """
        raise NotImplementedError("Subclasses must implement encode method")

    def encode_batch(self, input, is_pretokenized=False, add_special_tokens=False):
        """
        Encode the given batch of inputs.

        Example:
            Here are some examples of the inputs that are accepted::

                encode_batch([
                    "A single sequence",
                    "Another single sequence",
                ])

        Args:
            input (List[:obj:`str`]):
                A list of sequences to encode.
            is_pretokenized (:obj:`bool`, defaults to :obj:`False`):
                Whether the input is already pre-tokenized
            add_special_tokens (:obj:`bool`, defaults to :obj:`False`):
                Whether to add the special tokens

        Returns:
            A :obj:`List` of :class:`~tokenizers.Encoding`: The encoded batch
        """
        return [self.encode(sequence, pair=None, is_pretokenized=is_pretokenized, add_special_tokens=add_special_tokens)
                for sequence in input]

    def encode_batch_fast(self, input, is_pretokenized=False, add_special_tokens=False):
        """
        Encode the given batch of inputs. This method is faster than `encode_batch`
        because it doesn't keep track of offsets, they will be all zeros.

        Example:
            Here are some examples of the inputs that are accepted::

                encode_batch_fast([
                    "A single sequence",
                    ("A tuple with a sequence", "And its pair"),
                    [ "A", "pre", "tokenized", "sequence" ],
                    ([ "A", "pre", "tokenized", "sequence" ], "And its pair")
                ])

        Args:
            input (A :obj:`List`/:obj:`Tuple` of :obj:`~tokenizers.EncodeInput`):
                A list of single sequences or pair sequences to encode. Each sequence
                can be either raw text or pre-tokenized, according to the ``is_pretokenized``
                argument:

                - If ``is_pretokenized=False``: :class:`~tokenizers.TextEncodeInput`
                - If ``is_pretokenized=True``: :class:`~tokenizers.PreTokenizedEncodeInput`

            is_pretokenized (:obj:`bool`, defaults to :obj:`False`):
                Whether the input is already pre-tokenized

            add_special_tokens (:obj:`bool`, defaults to :obj:`False`):
                Whether to add the special tokens

        Returns:
            A :obj:`List` of :class:`~tokenizers.Encoding`: The encoded batch
        """
        logger.warning("Fast batch encoding is not supported by this backend, using regular batch encoding")
        return self.encode_batch(input, is_pretokenized=is_pretokenized, add_special_tokens=add_special_tokens)

    @property
    def encode_special_tokens(self):
        """
        Whether to use special tokens during encoding.
        When True, special tokens are treated as normal tokens.
        When False, special tokens are treated specially by the tokenizer.
        """
        return self._encode_special_tokens

    @encode_special_tokens.setter
    def encode_special_tokens(self, value):
        """Set whether to encode special tokens."""
        self._encode_special_tokens = value

    @staticmethod
    def from_buffer(buffer):
        """
        Instantiate a new :class:`~tokenizers.Tokenizer` from the given buffer.

        Args:
            buffer (:obj:`bytes`):
                A buffer containing a previously serialized :class:`~tokenizers.Tokenizer`

        Returns:
            :class:`~tokenizers.Tokenizer`: The new tokenizer
        """
        logger.warning("Loading from buffer is not supported by this backend")
        return None

    @staticmethod
    def from_file(path):
        """
        Instantiate a new :class:`~tokenizers.Tokenizer` from the file at the given path.

        Args:
            path (:obj:`str`):
                A path to a local JSON file representing a previously serialized
                :class:`~tokenizers.Tokenizer`

        Returns:
            :class:`~tokenizers.Tokenizer`: The new tokenizer
        """
        logger.warning("Loading from file is not supported by this backend")
        return None

    @staticmethod
    def from_pretrained(identifier, revision="main", token=None):
        """
        Instantiate a new :class:`~tokenizers.Tokenizer` from an existing file on the
        Hugging Face Hub.

        Args:
            identifier (:obj:`str`):
                The identifier of a Model on the Hugging Face Hub, that contains
                a tokenizer.json file
            revision (:obj:`str`, defaults to `main`):
                A branch or commit id
            token (:obj:`str`, `optional`, defaults to `None`):
                An optional auth token used to access private repositories on the
                Hugging Face Hub

        Returns:
            :class:`~tokenizers.Tokenizer`: The new tokenizer
        """
        logger.warning("Loading pretrained tokenizer is not supported by this backend")
        return None

    @staticmethod
    def from_str(json):
        """
        Instantiate a new :class:`~tokenizers.Tokenizer` from the given JSON string.

        Args:
            json (:obj:`str`):
                A valid JSON string representing a previously serialized
                :class:`~tokenizers.Tokenizer`

        Returns:
            :class:`~tokenizers.Tokenizer`: The new tokenizer
        """
        logger.warning("Loading from JSON string is not supported by this backend")
        return None

    def get_added_tokens_decoder(self):
        """
        Get the underlying vocabulary

        Returns:
            :obj:`Dict[int, AddedToken]`: The vocabulary
        """
        logger.warning("Getting added tokens decoder is not supported by this backend")
        return {}

    def get_vocab(self, with_added_tokens=True):
        """
        Get the underlying vocabulary

        Args:
            with_added_tokens (:obj:`bool`, defaults to :obj:`True`):
                Whether to include the added tokens

        Returns:
            :obj:`Dict[str, int]`: The vocabulary
        """
        raise NotImplementedError("Subclasses must implement get_vocab method")

    def get_vocab_size(self, with_added_tokens=True):
        """
        Get the size of the underlying vocabulary

        Args:
            with_added_tokens (:obj:`bool`, defaults to :obj:`True`):
                Whether to include the added tokens

        Returns:
            :obj:`int`: The size of the vocabulary
        """
        raise NotImplementedError("Subclasses must implement get_vocab_size method")

    def id_to_token(self, id):
        """
        Convert the given id to its corresponding token if it exists

        Args:
            id (:obj:`int`):
                The id to convert

        Returns:
            :obj:`Optional[str]`: An optional token, :obj:`None` if out of vocabulary
        """
        raise NotImplementedError("Subclasses must implement id_to_token method")

    def token_to_id(self, token):
        """
        Convert the given token to its corresponding id if it exists

        Args:
            token (:obj:`str`):
                The token to convert

        Returns:
            :obj:`Optional[int]`: An optional id, :obj:`None` if out of vocabulary
        """
        raise NotImplementedError("Subclasses must implement token_to_id method")

    @property
    def model(self):
        """The :class:`~tokenizers.models.Model` in use by the Tokenizer"""
        logger.warning("Accessing tokenizer model is not supported by this backend")
        return None

    def no_padding(self):
        """Disable padding"""
        logger.warning("Padding is not supported by this backend")
        return self

    def no_truncation(self):
        """Disable truncation"""
        logger.warning("Truncation is not supported by this backend")
        return self

    @property
    def normalizer(self):
        """The `optional` :class:`~tokenizers.normalizers.Normalizer` in use by the Tokenizer"""
        logger.warning("Accessing normalizer is not supported by this backend")
        return None

    def num_special_tokens_to_add(self, is_pair):
        """
        Return the number of special tokens that would be added for single/pair sentences.
        :param is_pair: Boolean indicating if the input would be a single sentence or a pair
        :return:
        """
        logger.warning("Number of special tokens to add is not supported by this backend")
        return 0

    @property
    def padding(self):
        """
        Get the current padding parameters

        `Cannot be set, use` :meth:`~tokenizers.Tokenizer.enable_padding` `instead`

        Returns:
            (:obj:`dict`, `optional`):
                A dict with the current padding parameters if padding is enabled
        """
        return None

    def post_process(self, encoding, pair=None, add_special_tokens=False):
        """
        Apply all the post-processing steps to the given encodings.

        The various steps are:

            1. Truncate according to the set truncation params (provided with
               :meth:`~tokenizers.Tokenizer.enable_truncation`)
            2. Apply the :class:`~tokenizers.processors.PostProcessor`
            3. Pad according to the set padding params (provided with
               :meth:`~tokenizers.Tokenizer.enable_padding`)

        Args:
            encoding (:class:`~tokenizers.Encoding`):
                The :class:`~tokenizers.Encoding` corresponding to the main sequence.

            pair (:class:`~tokenizers.Encoding`, `optional`):
                An optional :class:`~tokenizers.Encoding` corresponding to the pair sequence.

            add_special_tokens (:obj:`bool`):
                Whether to add the special tokens

        Returns:
            :class:`~tokenizers.Encoding`: The final post-processed encoding
        """
        logger.warning("Post-processing is not supported by this backend")
        return encoding

    @property
    def post_processor(self):
        """The `optional` :class:`~tokenizers.processors.PostProcessor` in use by the Tokenizer"""
        logger.warning("Post-processor is not supported by this backend")
        return None

    @property
    def pre_tokenizer(self):
        """The `optional` :class:`~tokenizers.pre_tokenizers.PreTokenizer` in use by the Tokenizer"""
        logger.warning("Pre-tokenizer is not supported by this backend")
        return None

    def save(self, path, pretty=True):
        """
        Save the :class:`~tokenizers.Tokenizer` to the file at the given path.

        Args:
            path (:obj:`str`):
                A path to a file in which to save the serialized tokenizer.

            pretty (:obj:`bool`, defaults to :obj:`True`):
                Whether the JSON file should be pretty formatted.
        """
        logger.warning("Saving tokenizer is not supported by this backend")

    def to_str(self, pretty=False):
        """
        Gets a serialized string representing this :class:`~tokenizers.Tokenizer`.

        Args:
            pretty (:obj:`bool`, defaults to :obj:`False`):
                Whether the JSON string should be pretty formatted.

        Returns:
            :obj:`str`: A string representing the serialized Tokenizer
        """
        logger.warning("Serializing to string is not supported by this backend")
        return ""

    def train(self, files, trainer=None):
        """
        Train the Tokenizer using the given files.

        Reads the files line by line, while keeping all the whitespace, even new lines.
        If you want to train from data store in-memory, you can check
        :meth:`~tokenizers.Tokenizer.train_from_iterator`

        Args:
            files (:obj:`List[str]`):
                A list of path to the files that we should use for training

            trainer (:obj:`~tokenizers.trainers.Trainer`, `optional`):
                An optional trainer that should be used to train our Model
        """
        logger.warning("Training is not supported by this backend")

    def train_from_iterator(self, iterator, trainer=None, length=None):
        """
        Train the Tokenizer using the provided iterator.

        You can provide anything that is a Python Iterator

            * A list of sequences :obj:`List[str]`
            * A generator that yields :obj:`str` or :obj:`List[str]`
            * A Numpy array of strings
            * ...

        Args:
            iterator (:obj:`Iterator`):
                Any iterator over strings or list of strings

            trainer (:obj:`~tokenizers.trainers.Trainer`, `optional`):
                An optional trainer that should be used to train our Model

            length (:obj:`int`, `optional`):
                The total number of sequences in the iterator. This is used to
                provide meaningful progress tracking
        """
        logger.warning("Training from iterator is not supported by this backend")

    @property
    def truncation(self):
        """
        Get the currently set truncation parameters

        `Cannot set, use` :meth:`~tokenizers.Tokenizer.enable_truncation` `instead`

        Returns:
            (:obj:`dict`, `optional`):
                A dict with the current truncation parameters if truncation is enabled
        """
        logger.warning("Truncation parameters are not supported by this backend")
        return None
