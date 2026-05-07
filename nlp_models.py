import os
import math

try:
    import torch
    import torch.nn as nn
    from torch.utils.data import DataLoader, TensorDataset
    from transformers import BertTokenizer, BertModel, RobertaTokenizer, RobertaModel
    TORCH_AVAILABLE = True
except ImportError:
    TORCH_AVAILABLE = False
    print("Warning: PyTorch and Transformers are required to run this script fully.")
    print("Please install them using: pip install torch transformers")

# ==============================================================================
# 1. Custom Recurrent Neural Network (RNN) for Text Classification
# ==============================================================================
class TextClassificationRNN(nn.Module):
    """
    A comprehensive Recurrent Neural Network (RNN) implementation from scratch.
    Includes an embedding layer, a multi-layer RNN, and a fully connected 
    classification head with dropout for regularization.
    """
    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim, n_layers, bidirectional, dropout):
        super().__init__()
        # Embedding layer converts integer word indices to dense vectors
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        
        # The RNN layer. We can make it multi-layered and bidirectional
        self.rnn = nn.RNN(embedding_dim, 
                          hidden_dim, 
                          num_layers=n_layers, 
                          bidirectional=bidirectional, 
                          batch_first=True,
                          dropout=dropout if n_layers > 1 else 0)
        
        # Fully connected layer for the final classification
        # If bidirectional, the hidden state size is doubled
        fc_input_dim = hidden_dim * 2 if bidirectional else hidden_dim
        self.fc = nn.Linear(fc_input_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, text, text_lengths):
        # text shape: [batch_size, sequence_length]
        embedded = self.dropout(self.embedding(text))
        
        # Pack sequence to ignore padding tokens during RNN computation (Performance Optimization)
        packed_embedded = nn.utils.rnn.pack_padded_sequence(embedded, text_lengths.cpu(), batch_first=True, enforce_sorted=False)
        
        # Pass packed sequences through RNN
        packed_output, hidden = self.rnn(packed_embedded)
        
        # hidden shape: [num_layers * num_directions, batch_size, hidden_dim]
        if self.rnn.bidirectional:
            # Concatenate the final forward and backward hidden states
            hidden = self.dropout(torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1))
        else:
            hidden = self.dropout(hidden[-1,:,:])
            
        return self.fc(hidden)

# ==============================================================================
# 2. Long Short-Term Memory (LSTM) for Text Classification
# ==============================================================================
class TextClassificationLSTM(nn.Module):
    """
    A comprehensive Long Short-Term Memory (LSTM) implementation.
    LSTMs mitigate the vanishing gradient problem in standard RNNs using a cell state
    and gating mechanisms (input, forget, output gates).
    """
    def __init__(self, vocab_size, embedding_dim, hidden_dim, output_dim, n_layers, bidirectional, dropout):
        super().__init__()
        self.embedding = nn.Embedding(vocab_size, embedding_dim)
        
        # LSTM layer instead of standard RNN
        self.lstm = nn.LSTM(embedding_dim, 
                           hidden_dim, 
                           num_layers=n_layers, 
                           bidirectional=bidirectional, 
                           batch_first=True,
                           dropout=dropout if n_layers > 1 else 0)
        
        fc_input_dim = hidden_dim * 2 if bidirectional else hidden_dim
        self.fc = nn.Linear(fc_input_dim, output_dim)
        self.dropout = nn.Dropout(dropout)
        
    def forward(self, text, text_lengths):
        embedded = self.dropout(self.embedding(text))
        
        packed_embedded = nn.utils.rnn.pack_padded_sequence(embedded, text_lengths.cpu(), batch_first=True, enforce_sorted=False)
        
        # LSTM returns both hidden states and cell states
        packed_output, (hidden, cell) = self.lstm(packed_embedded)
        
        if self.lstm.bidirectional:
            hidden = self.dropout(torch.cat((hidden[-2,:,:], hidden[-1,:,:]), dim=1))
        else:
            hidden = self.dropout(hidden[-1,:,:])
            
        return self.fc(hidden)

# ==============================================================================
# 3. BERT (Bidirectional Encoder Representations from Transformers) Setup
# ==============================================================================
def setup_bert_model(num_labels=2):
    """
    Sets up a full BERT model with a custom classification head on top of the 
    [CLS] token representation.
    """
    print("\n--- Initializing BERT Architecture ---")
    
    # Load tokenizer and model
    # Note: 'prajjwal1/bert-tiny' is used to keep downloads small. 
    # Use 'bert-base-uncased' for production.
    tokenizer = BertTokenizer.from_pretrained('prajjwal1/bert-tiny') 
    bert_base = BertModel.from_pretrained('prajjwal1/bert-tiny')
    
    class BERTClassifier(nn.Module):
        def __init__(self, bert_model, num_labels):
            super().__init__()
            self.bert = bert_model
            self.dropout = nn.Dropout(0.1)
            # Ensure the classification head matches the BERT hidden size
            self.classifier = nn.Linear(self.bert.config.hidden_size, num_labels)
            
        def forward(self, input_ids, attention_mask):
            # Pass inputs through base BERT
            outputs = self.bert(input_ids=input_ids, attention_mask=attention_mask)
            
            # Use the pooled output which represents the [CLS] token context
            pooled_output = outputs.pooler_output
            pooled_output = self.dropout(pooled_output)
            
            # Produce final logits
            return self.classifier(pooled_output)
            
    model = BERTClassifier(bert_base, num_labels)
    return tokenizer, model

# ==============================================================================
# 4. RoBERTa (Robustly Optimized BERT Pretraining Approach) Setup
# ==============================================================================
def setup_roberta_model(num_labels=2):
    """
    Sets up a RoBERTa model. RoBERTa modifies key hyperparameters in BERT, 
    removes the next-sequence pretraining objective, and trains with much larger mini-batches.
    """
    print("\n--- Initializing RoBERTa Architecture ---")
    tokenizer = RobertaTokenizer.from_pretrained('roberta-base')
    
    # Use un-pretrained config here to avoid massive downloads for demonstration purposes.
    # In practice, use: RobertaModel.from_pretrained('roberta-base')
    from transformers import RobertaConfig
    config = RobertaConfig.from_pretrained('roberta-base', num_labels=num_labels)
    roberta_base = RobertaModel(config) 
    
    class RoBERTaClassifier(nn.Module):
        def __init__(self, roberta_model, num_labels):
            super().__init__()
            self.roberta = roberta_model
            self.classifier = nn.Linear(self.roberta.config.hidden_size, num_labels)
            
        def forward(self, input_ids, attention_mask):
            outputs = self.roberta(input_ids=input_ids, attention_mask=attention_mask)
            
            # RoBERTa doesn't always have a pooler output by default, 
            # so we manually extract the first token (equivalent to [CLS] in BERT, <s> in RoBERTa)
            sequence_output = outputs.last_hidden_state
            cls_token_state = sequence_output[:, 0, :]
            
            return self.classifier(cls_token_state)
            
    model = RoBERTaClassifier(roberta_base, num_labels)
    return tokenizer, model

# ==============================================================================
# 5. Full Training Loop Demonstration Function
# ==============================================================================
def demonstrate_training_loop():
    """
    Demonstrates a complete training iteration (forward pass, loss, backward pass, optimizer step)
    for the custom LSTM model using generated dummy text data.
    """
    print("\n--- Demonstrating Training Loop (LSTM) ---")
    
    # Model Hyperparameters
    VOCAB_SIZE = 5000
    EMBEDDING_DIM = 100
    HIDDEN_DIM = 256
    OUTPUT_DIM = 1
    N_LAYERS = 2
    BIDIRECTIONAL = True
    DROPOUT = 0.5
    
    # Training Hyperparameters
    BATCH_SIZE = 16
    SEQ_LEN = 20
    LEARNING_RATE = 1e-3
    
    # Initialize the Model
    model = TextClassificationLSTM(VOCAB_SIZE, EMBEDDING_DIM, HIDDEN_DIM, OUTPUT_DIM, N_LAYERS, BIDIRECTIONAL, DROPOUT)
    print(model)
    
    # Dummy Data Generation (Simulating a batch of tokenized sentences)
    print(f"\nGenerating dummy batch: {BATCH_SIZE} samples, max sequence length {SEQ_LEN}")
    dummy_text = torch.randint(0, VOCAB_SIZE, (BATCH_SIZE, SEQ_LEN))
    dummy_lengths = torch.tensor([SEQ_LEN] * BATCH_SIZE)
    dummy_labels = torch.randint(0, 2, (BATCH_SIZE, 1)).float()
    
    # Define Loss Function and Optimizer
    criterion = nn.BCEWithLogitsLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    
    # -----------------------------
    # ONE TRAINING STEP
    # -----------------------------
    model.train()           # Set model to training mode
    optimizer.zero_grad()   # Clear previous gradients
    
    print("1. Performing Forward Pass...")
    predictions = model(dummy_text, dummy_lengths)
    
    print("2. Computing Loss...")
    loss = criterion(predictions, dummy_labels)
    print(f"   Computed Batch Loss: {loss.item():.4f}")
    
    print("3. Performing Backward Pass (Backpropagation)...")
    loss.backward()
    
    print("4. Updating Model Weights...")
    optimizer.step()
    
    print("-> Training step completed successfully!")


# ==============================================================================
# Main Execution
# ==============================================================================
if __name__ == "__main__":
    print("======================================================")
    print(" Advanced NLP Architectures: RNN, LSTM, BERT, RoBERTa ")
    print("======================================================")
    
    if not TORCH_AVAILABLE:
        print("\n[!] Exiting because required libraries are not installed.")
        print("[!] Please run: pip install torch transformers")
    else:
        # Run standard neural network demo (RNN / LSTM)
        demonstrate_training_loop()
        
        # Run Transformers demo
        try:
            bert_tok, bert_model = setup_bert_model()
            sample_text = ["This is a positive movie review.", "I absolutely hated this movie!"]
            encoded = bert_tok(sample_text, padding=True, truncation=True, return_tensors='pt')
            
            print("BERT Input IDs Shape:", encoded['input_ids'].shape)
            out = bert_model(encoded['input_ids'], encoded['attention_mask'])
            print("BERT Classification Logits Shape:", out.shape)
        except Exception as e:
            print("BERT setup skipped due to error:", e)
            
        try:
            roberta_tok, roberta_model = setup_roberta_model()
            encoded_rob = roberta_tok(sample_text, padding=True, truncation=True, return_tensors='pt')
            
            print("RoBERTa Input IDs Shape:", encoded_rob['input_ids'].shape)
            out_rob = roberta_model(encoded_rob['input_ids'], encoded_rob['attention_mask'])
            print("RoBERTa Classification Logits Shape:", out_rob.shape)
        except Exception as e:
            print("RoBERTa setup skipped due to error:", e)
            
        print("\nAll demonstrations completed.")

"""
======================================================
                 EXPECTED OUTPUT
======================================================
======================================================
 Advanced NLP Architectures: RNN, LSTM, BERT, RoBERTa 
======================================================

--- Demonstrating Training Loop (LSTM) ---
TextClassificationLSTM(
  (embedding): Embedding(5000, 100)
  (lstm): LSTM(100, 256, num_layers=2, batch_first=True, dropout=0.5, bidirectional=True)
  (fc): Linear(in_features=512, out_features=1, bias=True)
  (dropout): Dropout(p=0.5, inplace=False)
)

Generating dummy batch: 16 samples, max sequence length 20
1. Performing Forward Pass...
2. Computing Loss...
   Computed Batch Loss: 0.6953
3. Performing Backward Pass (Backpropagation)...
4. Updating Model Weights...
-> Training step completed successfully!

--- Initializing BERT Architecture ---
BERT Input IDs Shape: torch.Size([2, 10])
BERT Classification Logits Shape: torch.Size([2, 2])

--- Initializing RoBERTa Architecture ---
RoBERTa Input IDs Shape: torch.Size([2, 9])
RoBERTa Classification Logits Shape: torch.Size([2, 2])

All demonstrations completed.
"""
