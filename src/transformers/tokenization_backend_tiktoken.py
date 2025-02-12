from typing import List, Optional, Union
import json
import tiktoken
from huggingface_hub import hf_hub_download
from .utils import logging
from .tokenization_custom_backend_base import EncodingFastCustomBase, TokenizerFastCustomBase
from .convert_slow_tokenizer import bytes_to_unicode


logger = logging.get_logger(__name__)


class TiktokenEncoding(EncodingFastCustomBase):
    """Implementation of the tokenizers.Encoding interface for tiktoken backend."""
    pass  # All functionality inherited from base class


class TokenizerFastTiktoken(TokenizerFastCustomBase):
    """Implementation of the tokenizers.Tokenizer interface for tiktoken backend."""

    def __init__(self, model_id: str, **kwargs):
        """Initialize the tiktoken tokenizer from a HuggingFace model ID

        Args:
            model_id (str): HuggingFace model ID to load tokenizer from
        """
        super().__init__('python3.10/site-packages/tiktoken/_tiktoken.cpython-310-x86_64-linux-gnu.so', **kwargs)

        # Download and load the tokenizer.json file
        try:
            tokenizer_file = hf_hub_download(model_id, "tokenizer.json")
            with open(tokenizer_file, 'r') as f:
                tokenizer_config = json.load(f)
        except Exception as e:
            raise ValueError(f"Could not load tokenizer.json from {model_id}: {e}")

        # Get byte encoder mapping
        byte_encoder = bytes_to_unicode()
        byte_decoder = {v: k for k, v in byte_encoder.items()}

        # Extract vocabulary and convert unicode tokens back to bytes
        vocab = {}
        for token, rank in tokenizer_config["model"]["vocab"].items():
            # Convert each character in the token to its byte representation
            try:
                byte_token = b"".join(bytes([byte_decoder[c]]) for c in token)
                vocab[byte_token] = rank
            except Exception as e:
                logger.warning(f"Could not convert token {token} to bytes: {e}")
                continue

        # Extract special tokens
        special_tokens = {
            token["content"]: token["id"]
            for token in tokenizer_config.get("added_tokens", [])
            if token.get("special", False)
        }

        # Extract regex pattern from pre_tokenizer if it exists
        pat_str = r"(?i:'s|'t|'re|'ve|'m|'ll|'d)|[^\r\n\p{L}\p{N}]?\p{L}+|\p{N}{1,3}| ?[^\s\p{L}\p{N}]+[\r\n]*|\s*[\r\n]+|\s+(?!\S)|\s+"  # From llama3
        pat_str_found = False
        if "pre_tokenizer" in tokenizer_config:
            pre_tokenizer = tokenizer_config["pre_tokenizer"]
            if pre_tokenizer["type"] == "Sequence":
                for pretokenizer in pre_tokenizer["pretokenizers"]:
                    if pretokenizer["type"] == "Split" and "pattern" in pretokenizer:
                        if "Regex" in pretokenizer["pattern"]:
                            pat_str = pretokenizer["pattern"]["Regex"]
                            pat_str_found = True
                            break
        if not pat_str_found:
            logger.warning(f"Could not find regex pattern in tokenizer.json for {model_id}, using default pattern")

        # Initialize tiktoken encoding with the extracted vocab and special tokens
        self.encoding = tiktoken.Encoding(
            name=model_id,
            pat_str=pat_str,
            mergeable_ranks=vocab,
            special_tokens=special_tokens
        )

    def decode(self, ids, skip_special_tokens=True):
        """Decode the given list of ids back to a string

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
            ids = [id for id in ids if id != self.encoding.special_tokens_set]

        # Decode using tiktoken
        get_decoded = lambda: self.encoding.decode_bytes(ids)
        decoded = self.bfa.run_with_flips(get_decoded)
        return decoded.decode("utf-8", errors="replace")

    def encode(self, sequence, pair=None, is_pretokenized=False, add_special_tokens=False):
        """Encode the given sequence. This method can process raw text sequences.

        Args:
            sequence (:obj:`str`):
                The main input sequence we want to encode.
            pair (:obj:`str`, `optional`):
                Not supported by tiktoken backend.
            is_pretokenized (:obj:`bool`, defaults to :obj:`False`):
                Not supported by tiktoken backend.
            add_special_tokens (:obj:`bool`, defaults to :obj:`False`):
                Whether to add the special tokens

        Returns:
            :class:`~tokenizers.Encoding`: The encoded result

        Raises:
            NotImplementedError: If pair sequences are provided as they're not supported
            NotImplementedError: If is_pretokenized=True as it's not supported
        """
        if pair is not None:
            raise NotImplementedError("tiktoken backend doesn't support paired sequences")

        if is_pretokenized:
            raise NotImplementedError("tiktoken backend doesn't support pre-tokenized inputs")

        # Encode using tiktoken
        allowed_special = set()
        if add_special_tokens:
            allowed_special.add(self.encoding.eot_token)
        if not self._encode_special_tokens:
            allowed_special = self.encoding.special_tokens_set

        text = sequence

        get_ids = lambda: self.encoding.encode(
            text,
            allowed_special=allowed_special,
            disallowed_special="all"
        )
        ids = self.bfa.run_with_flips(get_ids)

        # Get token strings for visualization
        tokens = [self.id_to_token(id) for id in ids]

        # Create special tokens mask
        special_tokens_mask = [1 if id in self.encoding._special_tokens.values() else 0 for id in ids]

        return TiktokenEncoding(
            ids=ids,
            tokens=tokens,
            special_tokens_mask=special_tokens_mask
        )

    def get_vocab(self, with_added_tokens=True):
        """Get the underlying vocabulary

        Args:
            with_added_tokens (:obj:`bool`, defaults to :obj:`True`):
                Whether to include the special tokens

        Returns:
            :obj:`Dict[str, int]`: The vocabulary
        """
        vocab = {}
        for token_bytes, token_id in self.encoding._mergeable_ranks.items():
            try:
                token_str = token_bytes.decode('utf-8', errors='replace')
                vocab[token_str] = token_id
            except:
                continue
        if with_added_tokens:
            for token_str, token_id in self.encoding._special_tokens.items():
                vocab[token_str] = token_id
        return vocab

    def get_vocab_size(self, with_added_tokens=True):
        """Get the size of the underlying vocabulary

        Args:
            with_added_tokens (:obj:`bool`, defaults to :obj:`True`):
                Whether to include the special tokens

        Returns:
            :obj:`int`: The size of the vocabulary
        """
        return self.encoding.n_vocab

    def id_to_token(self, id):
        """Convert the given id to its corresponding token if it exists

        Args:
            id (:obj:`int`):
                The id to convert

        Returns:
            :obj:`Optional[str]`: An optional token, :obj:`None` if out of vocabulary
        """
        try:
            token_bytes = self.encoding.decode_bytes([id])
            return token_bytes.decode('utf-8', errors='replace')
        except:
            # Check special tokens
            for token in self.encoding.special_tokens_set:
                if self.token_to_id(token) == id:
                    return token
            return None

    def token_to_id(self, token):
        """Convert the given token to its corresponding id if it exists

        Args:
            token (:obj:`str`):
                The token to convert

        Returns:
            :obj:`Optional[int]`: An optional id, :obj:`None` if out of vocabulary
        """
        # First check special tokens
        if token in self.encoding.special_tokens_set:
            return self.encoding._special_tokens[token]

        # Then try encoding the token
        try:
            ids = self.encoding.encode(token, disallowed_special=())
            return ids[0] if len(ids) == 1 else None
        except:
            return None

    @staticmethod
    def from_pretrained(identifier: str, revision: str = "main", token: Optional[str] = None):
        """
        Instantiate a new :class:`~tokenizers.Tokenizer` from an existing file on the
        Hugging Face Hub.

        Args:
            identifier (:obj:`str`):
                The identifier of a Model on the Hugging Face Hub
            revision (:obj:`str`, defaults to `main`):
                A branch or commit id
            token (:obj:`str`, `optional`, defaults to `None`):
                An optional auth token used to access private repositories on the
                Hugging Face Hub

        Returns:
            :class:`~tokenizers.Tokenizer`: The new tokenizer
        """
        return TokenizerFastTiktoken(identifier, revision=revision, token=token)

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
        config = json.loads(json)
        return TokenizerFastTiktoken(config["model_id"])
