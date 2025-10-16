import os
from collections import defaultdict

import dill
import torch
import pickle
import numpy as np
import pandas as pd
from tqdm import tqdm
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from transformers import AutoTokenizer, AutoModelForCausalLM

from modules.structs import Datasets, ConceptData


class TextFeatureExtractor:
    """
    Feature extractor for text data using transformer models.
    
    Supports multiple pooling methods:
    - 'max', 'mean', 'cls': Single token aggregation methods
    - 'last_token': Extract only the last token
    - 'random_tokens': Extract N random tokens per sentence (configurable via n_tokens, default=1)
                       When n=1: behaves like single random token extraction
                       When n>1: extracts N different random positions (no duplicates within sentence)
                       Token positions vary across different sentences
    """
    def __init__(self, model_name: str = 'Qwen/Qwen3-1.7B', raw_data_path: str = 'data/raw/', seed: int = 42):
        self.model_name = model_name
        self.raw_data_path = raw_data_path
        self.seed = seed
        self.tokenizer = None
        self.model = None
        self.device = torch.device("mps") if torch.backends.mps.is_available() else torch.device("cpu")
        # Configuration for random_tokens extraction: how many random tokens to extract per sentence
        self.n_tokens = 1  # Default: 1 token per sentence
        print(f"Using device: {self.device}")

    def _load_model_and_tokenizer(self):
        if self.tokenizer is None or self.model is None:
            print("Loading tokenizer and model (as cache not found)...")
            self.tokenizer = AutoTokenizer.from_pretrained(self.model_name)
            self.model = AutoModelForCausalLM.from_pretrained(
                self.model_name,
                device_map="auto",
                dtype="auto"
            )
            self.model.eval()

    def _get_hidden_states_for_sentences(self, sentences: list[str], pooling_method: str,
                                         batch_size: int = 8, seed: int = 42):
        if self.model is None or self.tokenizer is None:
            raise RuntimeError("Model and tokenizer must be loaded before extracting hidden states.")

        hidden_states_per_layer_list = []
        num_layers = self.model.config.num_hidden_layers
        batch_outputs_by_layer = [[] for _ in range(num_layers)]

        dataloader = DataLoader(sentences, batch_size=batch_size, shuffle=False)
        generator = torch.Generator().manual_seed(seed)

        for batch in tqdm(dataloader, desc="Extracting hidden states"):
            inputs = self.tokenizer(batch, return_tensors="pt", padding=True, truncation=True, max_length=512).to(
                self.device)
            with torch.no_grad():
                outputs = self.model(**inputs, output_hidden_states=True)

            active_token_lengths = inputs['attention_mask'].sum(dim=1)

            for layer_idx, layer_output in enumerate(outputs.hidden_states[1:]):
                if pooling_method == 'random_tokens':
                    # Extract n_tokens random tokens for each sample in the batch
                    # Returns shape: (batch_size * n_tokens, hidden_dim)
                    pooled_output = self._extract_random_tokens(layer_output, active_token_lengths, generator)
                else:
                    pooled_output = {
                        'max': lambda: layer_output.max(dim=1).values,
                        'mean': lambda: layer_output.mean(dim=1),
                        'cls': lambda: layer_output[:, 0, :],
                        'last_token': lambda: layer_output[:, -1, :],
                    }[pooling_method]().cpu()
                batch_outputs_by_layer[layer_idx].append(pooled_output)

        for layer_idx in range(num_layers):
            if batch_outputs_by_layer[layer_idx]:
                hidden_states_per_layer_list.append(torch.cat(batch_outputs_by_layer[layer_idx], dim=0))
            else:
                print(f"Warning: No hidden states collected for layer {layer_idx}. This might indicate an issue.")

        if hidden_states_per_layer_list:
            stacked_hidden_states = torch.stack(hidden_states_per_layer_list, dim=0)
        else:
            stacked_hidden_states = torch.empty(0, 0, 0)

        return stacked_hidden_states
    
    def _extract_random_tokens(self, layer_output: torch.Tensor, active_token_lengths: torch.Tensor, 
                               generator: torch.Generator) -> torch.Tensor:
        """
        Extract n_tokens random tokens from each sample in the batch.
        
        When n_tokens=1: Extracts one random token per sentence (equivalent to old random_token method)
        When n_tokens>1: Each sentence gets N different random token positions (no duplicates within same sentence)
        
        Tokens are only extracted from non-padding positions.
        
        Args:
            layer_output: Tensor of shape (batch_size, seq_len, hidden_dim)
            active_token_lengths: Tensor of shape (batch_size,) containing actual sequence lengths
            generator: Random number generator for reproducibility
        
        Returns:
            Tensor of shape (batch_size * n_tokens, hidden_dim) where N random tokens from each 
            sentence are extracted (different positions for each row)
        """
        batch_size, seq_len, hidden_dim = layer_output.shape
        all_tokens = []
        
        for i in range(batch_size):
            actual_len = active_token_lengths[i].item()
            # Number of tokens to extract (min of n_tokens and actual sequence length)
            num_to_extract = min(self.n_tokens, actual_len)
            
            # Generate random indices without replacement from [0, actual_len)
            # This ensures each token position is unique within this sentence
            random_indices = torch.randperm(actual_len, generator=generator)[:num_to_extract]
            
            # Extract tokens at the random positions
            tokens = layer_output[i, random_indices, :]
            all_tokens.append(tokens)
        
        # Concatenate all tokens from all samples: shape (total_tokens, hidden_dim)
        return torch.cat(all_tokens, dim=0).cpu()

    def prepare_sentences(self, sentences: list[str]):
        def get_messages(sentences):
            return [[{'role': 'system',
                      'content': "Determine if the following sentence is humorous. Respond with just one word of the following annotations: 'Humorous' if the sentence is funny, otherwise 'Not'."},
                     {'role': 'user', 'content': sentence + ' Annotation: '}]
                    for sentence in sentences]

        return [
            self.tokenizer.apply_chat_template(
                messages,
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False
            ) for messages in get_messages(sentences)
        ]

    def get(self, pooling_method: str, seed: int = 42, n_tokens: int = 1) -> Datasets:
        """
        Extract features from sentences using the specified pooling method.
        
        Args:
            pooling_method: One of 'max', 'mean', 'cls', 'last_token', 'random_tokens'
            seed: Random seed for reproducibility
            n_tokens: Number of random tokens to extract per sentence (only used for 'random_tokens' method)
                      Default=1 for backward compatibility. Use 20+ for training on multiple positions.
        
        Returns:
            Datasets object containing train, eval, and test data
        """
        if pooling_method not in ['max', 'mean', 'cls', 'last_token', 'random_tokens']:
            raise ValueError(
                f"Invalid pool method '{pooling_method}', must be 'max', 'mean', 'cls', 'last_token' or 'random_tokens'.")

        # Update n_tokens if provided (for random_tokens method)
        self.n_tokens = n_tokens
        
        # Include n_tokens in cache path for random_tokens method when n > 1
        if pooling_method == 'random_tokens' and n_tokens > 1:
            cache_file_path: str = f'data/preprocessed/extracted_data_{pooling_method}_{n_tokens}.dill'
        else:
            cache_file_path: str = f'data/preprocessed/extracted_data_{pooling_method}.dill'

        os.makedirs(os.path.dirname(cache_file_path), exist_ok=True)

        if os.path.exists(cache_file_path):
            print(f"Loading all data from cache: {cache_file_path}")
            with open(cache_file_path, 'rb') as file:
                return dill.load(file)

        print("Cache not found. Loading model, tokenizer, dataset and extracting features...")

        self._load_model_and_tokenizer()

        raw_data = self._load_raw_data().iloc[:10_000]

        train_df, eval_test_df = train_test_split(raw_data, test_size=0.3, random_state=self.seed)
        eval_df, test_df = train_test_split(eval_test_df, test_size=1 / 3, random_state=self.seed)

        dfs = {'train': train_df, 'eval': eval_df, 'test': test_df}

        data_to_cache = defaultdict(dict)

        for data_type, df in dfs.items():
            sentences = self.prepare_sentences(df['sentence'].tolist())
            labels = torch.tensor(df['gold'].tolist())
            
            print(f'{data_type.capitalize()} original samples: {len(sentences)} '
                  f'(Positive rate: {np.count_nonzero(labels) / labels.shape[0]:.4f})')

            print(f"Extracting {data_type} hidden states...")
            hidden_states = self._get_hidden_states_for_sentences(
                sentences, pooling_method=pooling_method, seed=seed)
            
            # For random_tokens method with n_tokens > 1, duplicate sentences and labels for each token
            if pooling_method == 'random_tokens' and n_tokens > 1:
                expanded_sentences, expanded_labels = self._expand_metadata_for_random_tokens(
                    sentences, labels)
                data_to_cache[data_type]['sentences'] = expanded_sentences
                data_to_cache[data_type]['labels'] = expanded_labels
                print(f'  After expansion: {len(expanded_sentences)} samples '
                      f'({len(expanded_sentences) / len(sentences):.1f}x multiplier)')
            else:
                data_to_cache[data_type]['sentences'] = sentences
                data_to_cache[data_type]['labels'] = labels
            
            data_to_cache[data_type]['hidden_states'] = hidden_states

        datasets = Datasets(
            **{data_type: ConceptData(**concept_data) for data_type, concept_data in data_to_cache.items()})

        print(f"Saving all data to cache: {cache_file_path}")
        with open(cache_file_path, 'wb') as file:
            dill.dump(datasets, file)

        return datasets
    
    def _expand_metadata_for_random_tokens(self, sentences: list[str], labels: torch.Tensor) -> tuple[list[str], torch.Tensor]:
        """
        Expand sentences and labels to match the number of extracted random tokens.
        
        For each sentence, create n_tokens copies (or fewer if sequence is shorter).
        Used when n_tokens > 1 for the random_tokens method.
        
        Args:
            sentences: Original list of sentences
            labels: Original labels tensor
        
        Returns:
            Tuple of (expanded_sentences, expanded_labels)
        """
        expanded_sentences = []
        expanded_labels = []
        
        for i, sentence in enumerate(sentences):
            # Tokenize to get actual sequence length
            tokens = self.tokenizer(sentence, return_tensors='pt')
            actual_len = tokens['input_ids'].shape[1]
            
            # Number of tokens we'll extract for this sentence
            num_tokens = min(self.n_tokens, actual_len)
            
            # Duplicate sentence and label num_tokens times
            expanded_sentences.extend([sentence] * num_tokens)
            expanded_labels.extend([labels[i].item()] * num_tokens)
        
        return expanded_sentences, torch.tensor(expanded_labels)

    def _load_raw_data(self):
        with open(os.path.join(self.raw_data_path, 'humorous_oneliners.pickle'), 'rb') as file:
            humor = pickle.load(file)
        with open(os.path.join(self.raw_data_path, 'proverbs.pickle'), 'rb') as file:
            proverbs = pickle.load(file)
        with open(os.path.join(self.raw_data_path, 'reuters_headlines.pickle'), 'rb') as file:
            reuters = pickle.load(file)
        with open(os.path.join(self.raw_data_path, 'wiki_sentences.pickle'), 'rb') as file:
            wiki = pickle.load(file, encoding='utf-8')
        return pd.DataFrame({
            'sentence': humor + proverbs + reuters + wiki,
            'gold': ([1] * len(humor)) +
                    ([0] * len(proverbs + reuters + wiki))
        }).sample(frac=1, random_state=self.seed).reset_index(drop=True)


if __name__ == '__main__':
    import argparse
    
    parser = argparse.ArgumentParser(description='Extract features from text data')
    parser.add_argument('--method', type=str, default='last_token',
                        choices=['max', 'mean', 'cls', 'last_token', 'random_tokens'],
                        help='Pooling method to use')
    parser.add_argument('--n-tokens', type=int, default=1,
                        help='Number of random tokens to extract per sentence (only for random_tokens method)')
    
    args = parser.parse_args()
    
    extractor = TextFeatureExtractor()
    all_data = extractor.get(args.method, n_tokens=args.n_tokens)

    print("\n--- Data Overview ---")
    print(f"Train sentences count: {len(all_data.train.sentences)}")
    print(f"Train hidden states shape (num_layers, num_samples, hidden_dim): {all_data.train.hidden_states.shape}")
    print(f"Train labels shape: {all_data.train.labels.shape}")

    print(f"\nEval sentences count: {len(all_data.eval.sentences)}")
    print(f"Eval hidden states shape (num_layers, num_samples, hidden_dim): {all_data.eval.hidden_states.shape}")
    print(f"Eval labels shape: {all_data.eval.labels.shape}")

    print(f"\nTest sentences count: {len(all_data.test.sentences)}")
    print(f"Test hidden states shape (num_layers, num_samples, hidden_dim): {all_data.test.hidden_states.shape}")
    print(f"Test labels shape: {all_data.test.labels.shape}")

    print("\n--- Second call to get() (should load from cache) ---")
    extractor_cached = TextFeatureExtractor()
    all_data_cached = extractor_cached.get(args.method, n_tokens=args.n_tokens)
    print("Second call successful, data loaded from cache.")
