from llama_cpp import Llama
from .utils import logging
from .tokenization_custom_backend_base import EncodingFastCustomBase, TokenizerFastCustomBase


logger = logging.get_logger(__name__)


class LlamaCppEncoding(EncodingFastCustomBase):
    """Implementation of the tokenizers.Encoding interface for llama.cpp backend."""
    pass  # All functionality inherited from base class


class TokenizerFastLlamaCpp(TokenizerFastCustomBase):
    """Implementation of the tokenizers.Tokenizer interface for llama.cpp backend."""

    def __init__(self, config_file: str, **kwargs):
        super().__init__('python3.10/site-packages/llama_cpp/lib/libllama.so', **kwargs)
        self.llama = Llama(
            model_path=config_file, vocab_only=True, verbose=False, **kwargs
        )
        self._bos_token = self.llama.token_bos()
        self._eos_token = self.llama.token_eos()
        self._nl_token = self.llama.token_nl()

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
        if not ids:
            return ""

        # Convert to list if needed
        if isinstance(ids, (tuple, list)):
            ids = list(ids)
        else:
            ids = [ids]

        # Filter out special tokens if requested
        if skip_special_tokens:
            ids = [id for id in ids if id not in [self._bos_token, self._eos_token]]

        # Decode using llama.cpp
        get_decoded = lambda: self.llama.detokenize(ids)
        decoded = self.bfa.run_with_flips(get_decoded)
        return decoded.decode("utf-8", errors="replace")

    def encode(self, sequence, pair=None, is_pretokenized=False, add_special_tokens=False):
        """
        Encode the given sequence. This method can process raw text sequences.

        Args:
            sequence (:obj:`str`):
                The main input sequence we want to encode.
            pair (:obj:`str`, `optional`):
                An optional input sequence.
            is_pretokenized (:obj:`bool`, defaults to :obj:`False`):
                Not supported by llama.cpp backend.
            add_special_tokens (:obj:`bool`, defaults to :obj:`False`):
                Whether to add the special tokens

        Returns:
            :class:`~tokenizers.Encoding`: The encoded result

        Raises:
            NotImplementedError: If pair sequences are provided as they're not supported
            NotImplementedError: If is_pretokenized=True as it's not supported
        """
        if pair is not None:
            raise NotImplementedError("llama.cpp backend doesn't support paired sequences")

        if is_pretokenized:
            raise NotImplementedError("llama.cpp backend doesn't support pre-tokenized inputs")

        # Convert to bytes for llama.cpp
        if isinstance(sequence, str):
            text = sequence.encode("utf-8")
        else:
            raise ValueError("Input must be a string")

        # Tokenize using llama.cpp
        get_ids = lambda: self.llama.tokenize(text, add_bos=add_special_tokens, special=not self._encode_special_tokens)
        ids = self.bfa.run_with_flips(get_ids)

        # Create token strings for visualization
        tokens = [self.llama._model.token_get_text(id) for id in ids]

        # Create special tokens mask
        special_tokens_mask = [1 if id in [self._bos_token, self._eos_token] else 0 for id in ids]

        # Return a proper Encoding object
        return LlamaCppEncoding(
            ids=ids,
            tokens=tokens,
            special_tokens_mask=special_tokens_mask
        )

    def get_vocab(self, with_added_tokens=True):
        """
        Get the underlying vocabulary

        Args:
            with_added_tokens (:obj:`bool`, defaults to :obj:`True`):
                Whether to include the added tokens

        Returns:
            :obj:`Dict[str, int]`: The vocabulary
        """
        vocab = {}
        for i in range(self.llama.n_vocab()):
            token = self.llama._model.token_get_text(i)
            if token:
                vocab[token.decode("utf-8", errors="replace")] = i
        return vocab

    def get_vocab_size(self, with_added_tokens=True):
        """
        Get the size of the underlying vocabulary

        Args:
            with_added_tokens (:obj:`bool`, defaults to :obj:`True`):
                Whether to include the added tokens

        Returns:
            :obj:`int`: The size of the vocabulary
        """
        return self.llama.n_vocab()

    def id_to_token(self, id):
        """
        Convert the given id to its corresponding token if it exists

        Args:
            id (:obj:`int`):
                The id to convert

        Returns:
            :obj:`Optional[str]`: An optional token, :obj:`None` if out of vocabulary
        """
        token = self.llama._model.token_get_text(id)
        return token.decode("utf-8", errors="replace") if token else None

    def token_to_id(self, token):
        """
        Convert the given token to its corresponding id if it exists

        Args:
            token (:obj:`str`):
                The token to convert

        Returns:
            :obj:`Optional[int]`: An optional id, :obj:`None` if out of vocabulary
        """
        if isinstance(token, str):
            token = token.encode("utf-8")
        ids = self.llama.tokenize(token, add_bos=False)
        return ids[0] if len(ids) == 1 else None

    def num_special_tokens_to_add(self, is_pair):
        """
        Return the number of special tokens that would be added for single/pair sentences.
        :param is_pair: Boolean indicating if the input would be a single sentence or a pair
        :return:
        """
        if is_pair:
            raise NotImplementedError("llama.cpp backend doesn't support paired sequences")
        return int(self.llama._model.add_bos_token()) + int(self.llama._model.add_eos_token())
