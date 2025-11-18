"""Improved Medical QA Model with Reasoning Enhancement for PubMedQA"""
import os
import torch
import numpy as np
import pandas as pd
from datasets import load_dataset
from tqdm import tqdm
from transformers import (
    AutoTokenizer, 
    AutoModelForSeq2SeqLM,
    AutoModelForSequenceClassification,
    Seq2SeqTrainer, 
    Trainer,
    Seq2SeqTrainingArguments,
    TrainingArguments,
    DataCollatorWithPadding,
    EvalPrediction
)
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report
import json
import re
from torch.utils.data import Dataset
import wandb
import evaluate
from evaluate import load

# Set seed for reproducibility
torch.manual_seed(42)
np.random.seed(42)

# Configuration
MODEL_NAME = "google/flan-t5-base"  # Using large model for better performance
VERIFIER_MODEL = "microsoft/deberta-v3-base"
MAX_LENGTH = 512
BATCH_SIZE = 1  # Reduced for stability
LEARNING_RATE = 3e-5
NUM_EPOCHS = 3
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

def preprocess_pubmedqa():
    """Load and preprocess the PubMedQA dataset"""
    dataset = load_dataset("qiaojin/PubMedQA", "pqa_labeled")
    df = pd.DataFrame(dataset['train'])
    
    def process_context(row):
        contexts = row['context']['contexts']
        labels = row['context']['labels']
        return " ".join([f"{label}: {ctx}" for ctx, label in zip(contexts, labels)]).strip()
    
    df['processed_context'] = df.apply(process_context, axis=1)
    label_map = {'yes': 0, 'no': 1, 'maybe': 2}
    df['label'] = df['final_decision'].map(label_map)
    
    # Create input formats
    df['qa_input'] = f"Medical Question: {df['question']}\n\nContext: {df['processed_context']}"
    df['reasoning_input'] = f"Generate medical reasoning:\n\n{df['qa_input']}"
    df['verification_input'] = f"{df['qa_input']}\n\nReasoning: "
    
    train_df, eval_df = train_test_split(df, test_size=0.2, random_state=42, stratify=df['label'])
    return train_df, eval_df, label_map

class ReasoningDataset(Dataset):
    def __init__(self, df, tokenizer, max_length):
        self.df = df
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self): return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        inputs = self.tokenizer(
            row['reasoning_input'],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        outputs = self.tokenizer(
            row['long_answer'],
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        return {
            "input_ids": inputs.input_ids.squeeze(),
            "attention_mask": inputs.attention_mask.squeeze(),
            "labels": outputs.input_ids.squeeze()
        }

class QADataset(Dataset):
    def __init__(self, df, tokenizer, max_length):
        self.df = df
        self.tokenizer = tokenizer
        self.max_length = max_length
        
    def __len__(self): return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        inputs = self.tokenizer(
            f"{row['qa_input']}\n\nReasoning: {row['long_answer']}",
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        outputs = self.tokenizer(
            row['final_decision'],
            max_length=10,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        return {
            "input_ids": inputs.input_ids.squeeze(),
            "attention_mask": inputs.attention_mask.squeeze(),
            "labels": outputs.input_ids.squeeze()
        }

class VerificationDataset(Dataset):
    def __init__(self, df, tokenizer, max_length):
        self.df = df
        self.tokenizer = tokenizer
        self.max_length = max_length
        self.label_map = {'yes': 0, 'no': 1, 'maybe': 2}
        
    def __len__(self): return len(self.df)
    
    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        inputs = self.tokenizer(
            f"{row['verification_input']}{row['long_answer']}",
            max_length=self.max_length,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        )
        return {
            "input_ids": inputs.input_ids.squeeze(),
            "attention_mask": inputs.attention_mask.squeeze(),
            "labels": torch.tensor(self.label_map[row['final_decision']])
        }

class EnhancedSeq2SeqTrainer(Seq2SeqTrainer):
    def __init__(self, *args, tokenizer=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.tokenizer = tokenizer
        self.metrics = {
            'rouge': load("rouge"),
            'bleu': load("bleu"),
            'bertscore': load("bertscore")
        }

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        if(eval_dataset is None or len(eval_dataset)==0):
            return {}
        eval_result = super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)
        
        # Generate predictions
        predictions, labels = self.predict(eval_dataset)
        predictions = np.where(predictions != -100, predictions, self.tokenizer.pad_token_id)
        decoded_preds = self.tokenizer.batch_decode(predictions, skip_special_tokens=True)
        decoded_labels = self.tokenizer.batch_decode(np.where(labels != -100, labels, self.tokenizer.pad_token_id), skip_special_tokens=True)

        # Calculate metrics
        eval_result.update({
            f"{metric_key_prefix}_rouge1": self.metrics['rouge'].compute(
                predictions=decoded_preds, references=decoded_labels, use_stemmer=True)["rouge1"],
            f"{metric_key_prefix}_rouge2": self.metrics['rouge'].compute(
                predictions=decoded_preds, references=decoded_labels, use_stemmer=True)["rouge2"],
            f"{metric_key_prefix}_rougeL": self.metrics['rouge'].compute(
                predictions=decoded_preds, references=decoded_labels, use_stemmer=True)["rougeL"],
            f"{metric_key_prefix}_bleu": self.metrics['bleu'].compute(
                predictions=decoded_preds, references=[[ref] for ref in decoded_labels])["bleu"],
            f"{metric_key_prefix}_bertscore_f1": np.mean(self.metrics['bertscore'].compute(
                predictions=decoded_preds, references=decoded_labels, lang="en")["f1"])
        })
        return eval_result

def fine_tune_reasoning_generator(train_df, eval_df):
    print("Fine-tuning reasoning generator...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(DEVICE)
    
    training_args = Seq2SeqTrainingArguments(
        output_dir="/ssd_scratch/karan.p/results_1/reasoning_generator_1",
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        predict_with_generate=True,
        generation_max_length=MAX_LENGTH,
        evaluation_strategy="no",#epoch" if eval_df else "no",
        save_strategy="epoch",
        logging_dir="./logs",
        report_to="wandb",
        learning_rate=LEARNING_RATE,
        warmup_ratio=0.1,
        weight_decay=0.01
    )
    
    trainer = EnhancedSeq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=ReasoningDataset(train_df, tokenizer, MAX_LENGTH),
        eval_dataset=ReasoningDataset(eval_df, tokenizer, MAX_LENGTH),
        tokenizer=tokenizer
    )
    trainer.train()
    model.save_pretrained("/ssd_scratch/karan.p/models_1/reasoning_generator")
    return model, tokenizer

def fine_tune_qa_model(train_df, eval_df):
    print("Fine-tuning QA model...")
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)
    model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME).to(DEVICE)
    
    training_args = Seq2SeqTrainingArguments(
        output_dir="/ssd_scratch/karan.p/results_1/qa_model_1",
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        predict_with_generate=True,
        generation_max_length=10,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_dir="./logs",
        report_to="wandb",
        learning_rate=LEARNING_RATE
    )
    
    trainer = EnhancedSeq2SeqTrainer(
        model=model,
        args=training_args,
        train_dataset=QADataset(train_df, tokenizer, MAX_LENGTH),
        eval_dataset=QADataset(eval_df, tokenizer, MAX_LENGTH),
        tokenizer=tokenizer
    )
    trainer.train()
    model.save_pretrained("/ssd_scratch/karan.p/models_1/qa_model")
    return model, tokenizer

def fine_tune_verification_model(train_df, eval_df, num_labels=3):
    print("Fine-tuning verification model...")
    tokenizer = AutoTokenizer.from_pretrained(VERIFIER_MODEL)
    model = AutoModelForSequenceClassification.from_pretrained(
        VERIFIER_MODEL, 
        num_labels=num_labels
    ).to(DEVICE)
    
    training_args = TrainingArguments(
        output_dir="/ssd_scratch/karan.p/results_1/verification_model_1",
        num_train_epochs=NUM_EPOCHS,
        per_device_train_batch_size=BATCH_SIZE,
        per_device_eval_batch_size=BATCH_SIZE,
        evaluation_strategy="epoch",
        save_strategy="epoch",
        logging_dir="./logs",
        report_to="wandb",
        learning_rate=LEARNING_RATE
    )
    
    trainer = Trainer(
        model=model,
        args=training_args,
        train_dataset=VerificationDataset(train_df, tokenizer, MAX_LENGTH),
        eval_dataset=VerificationDataset(eval_df, tokenizer, MAX_LENGTH),
        compute_metrics=lambda p: {'accuracy': accuracy_score(p.label_ids, np.argmax(p.predictions, axis=1))}
    )
    trainer.train()
    model.save_pretrained("/ssd_scratch/karan.p/models_1/verification_model")
    return model, tokenizer


def create_synthetic_reasoning_data(train_df, reasoning_model, tokenizer, num_samples=100):
    """
    Create synthetic reasoning examples by generating multiple reasoning paths
    for each question and using the verifier to select the best ones
    """
    print("Creating synthetic reasoning data...")
    
    synthetic_data = []
    
    for i, row in tqdm(train_df.head(num_samples).iterrows(), total=min(num_samples, len(train_df))):
        input_text = row['reasoning_input']
        
        # Generate 5 different reasoning paths
        for temp in [0.7, 0.8, 0.9, 1.0, 1.1]:
            inputs = tokenizer(
                input_text, 
                max_length=MAX_LENGTH, 
                padding="max_length", 
                truncation=True, 
                return_tensors="pt"
            ).to(DEVICE)
            
            # Generate reasoning with different temperature
            generated_ids = reasoning_model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_length=MAX_LENGTH,
                temperature=temp,
                num_return_sequences=1,
                do_sample=True,
                top_p=0.9
            )
            
            # Decode reasoning
            generated_reasoning = tokenizer.decode(generated_ids[0], skip_special_tokens=True)
            
            # Create synthetic example
            synthetic_example = {
                'question': row['question'],
                'processed_context': row['processed_context'],
                'long_answer': generated_reasoning,
                'final_decision': row['final_decision'],
                'label': row['label'],
                'qa_input': row['qa_input'],
                'reasoning_input': row['reasoning_input'],
                'verification_input': row['verification_input'],
            }
            
            synthetic_data.append(synthetic_example)
    
    # Convert to DataFrame
    synthetic_df = pd.DataFrame(synthetic_data)
    
    return synthetic_df


def train_with_reasoning_enhancement(train_df, eval_df, label_map):
    """Main training function using the reasoning enhancement pipeline"""
    # Initialize wandb for experiment tracking
    wandb.init(project="pubmedqa-reasoning-enhancement")
    
    # Step 1: Train a model to generate medical reasoning
    reasoning_model, reasoning_tokenizer = fine_tune_reasoning_generator(train_df, eval_df)
    
    # Step 2: Create synthetic reasoning data
    synthetic_df = create_synthetic_reasoning_data(train_df, reasoning_model, reasoning_tokenizer)
    
    # Step 3: Train verification model to evaluate reasoning quality
    verification_model, verification_tokenizer = fine_tune_verification_model(
        pd.concat([train_df, synthetic_df]), eval_df, num_labels=len(label_map)
    )
    
    # Step 4: Train final QA model with enhanced reasoning
    qa_model, qa_tokenizer = fine_tune_qa_model(
        pd.concat([train_df, synthetic_df]), eval_df
    )
    
    # End wandb run
    wandb.finish()
    
    return reasoning_model, reasoning_tokenizer, qa_model, qa_tokenizer, verification_model, verification_tokenizer

def evaluate_pipeline(eval_df, reasoning_model, reasoning_tokenizer, qa_model, qa_tokenizer, verification_model, verification_tokenizer):
    """Evaluate the full reasoning enhancement pipeline"""
    print("Evaluating the pipeline on the test set...")
    
    predictions = []
    ground_truth = []
    results = []
    from evaluate import load
    rouge = load("rouge")
    
    for i, row in tqdm(eval_df.iterrows(), total=len(eval_df)):
        # Step 1: Generate reasoning
        reasoning_input = row['reasoning_input']
        inputs = reasoning_tokenizer(
            reasoning_input, 
            max_length=MAX_LENGTH, 
            padding="max_length", 
            truncation=True, 
            return_tensors="pt"
        ).to(DEVICE)
        
        # Generate reasoning
        generated_ids = reasoning_model.generate(
            input_ids=inputs["input_ids"],
            attention_mask=inputs["attention_mask"],
            max_length=MAX_LENGTH,
            num_return_sequences=3,
            do_sample=True,
            top_p=0.9,
            temperature=0.8
        )
        
        best_reasoning = None
        best_score = -float('inf')
        
        # Score each generated reasoning
        for gen_ids in generated_ids:
            reasoning = reasoning_tokenizer.decode(gen_ids, skip_special_tokens=True)
            
            verification_input = row['verification_input'] + reasoning
            verification_inputs = verification_tokenizer(
                verification_input,
                max_length=MAX_LENGTH,
                padding="max_length",
                truncation=True,
                return_tensors="pt"
            ).to(DEVICE)
            
            with torch.no_grad():
                outputs = verification_model(**verification_inputs)
                scores = outputs.logits.squeeze()
                max_score = torch.max(scores).item()
                if max_score > best_score:
                    best_score = max_score
                    best_reasoning = reasoning
        
        # Step 2: Generate final answer
        qa_input = row['qa_input'] + "\n\nReasoning: " + best_reasoning
        qa_inputs = qa_tokenizer(
            qa_input,
            max_length=MAX_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        ).to(DEVICE)
        
        qa_output_ids = qa_model.generate(
            input_ids=qa_inputs["input_ids"],
            attention_mask=qa_inputs["attention_mask"],
            max_length=10
        )
        
        # Clean and extract answer
        predicted_answer = qa_tokenizer.decode(qa_output_ids[0], skip_special_tokens=True)
        
        def extract_answer(text):
            text = text.lower()
            if re.search(r"answer is yes|therefore,?\s+yes|conclusion is yes", text):
                return "yes"
            if re.search(r"answer is no|therefore,?\s+no|conclusion is no", text):
                return "no"
            return "maybe"
        
        # Store results
        results.append({
            'question': row['question'],
            'context': row['processed_context'],
            'reasoning': best_reasoning,
            'predicted_answer': predicted_answer,
            'true_answer': row['final_decision']
        })
        predictions.append(predicted_answer)
        ground_truth.append(row['final_decision'])
    
    # Calculate metrics
    generated_reasonings = [r['reasoning'] for r in results]
    true_reasonings = eval_df['long_answer'].tolist()
    
    rouge_scores = rouge.compute(
        predictions=generated_reasonings,
        references=true_reasonings,
        use_stemmer=True
    )
    accuracy = accuracy_score(ground_truth, predictions)
    report = classification_report(ground_truth, predictions)
    
    # Print results
    print(f"Pipeline Accuracy: {accuracy:.4f}")
    # print(f"ROUGE Scores: {eval_result['eval_rouge1']:.4f}, {eval_result['eval_rouge2']:.4f}, {eval_result['eval_rougeL']:.4f}")
    # print(f"BLEU Score: {eval_result['eval_bleu']:.4f}")
    # print(f"BERTScore F1: {eval_result['eval_bertscore_f1']:.4f}")
    # print("Classification Report:")
    print(report)
    
    # Save comprehensive results
    full_results = {
        "accuracy": accuracy,
        "rouge_scores": rouge_scores,
        "classification_report": report,
        "predictions": predictions,
        "ground_truth": ground_truth,
        "generated_reasonings": generated_reasonings,
        "true_reasonings": true_reasonings,
        "detailed_results": results
    }
    
    with open("/ssd_scratch/karan.p/results_1/pipeline_evaluation.json", "w") as f:
        json.dump(full_results, f, indent=4)
    
    return accuracy, report, rouge_scores


def inference_on_new_example(question, context, reasoning_model, reasoning_tokenizer, qa_model, qa_tokenizer, verification_model, verification_tokenizer):
    """Run inference on a new example"""
    # Prepare input
    qa_input = f"Medical Question: {question}\n\nContext: {context}"
    reasoning_input = f"Generate medical reasoning for the following question and context:\n\n{qa_input}"
    
    # Step 1: Generate reasoning
    inputs = reasoning_tokenizer(
        reasoning_input, 
        max_length=MAX_LENGTH, 
        padding="max_length", 
        truncation=True, 
        return_tensors="pt"
    ).to(DEVICE)
    
    # Generate multiple reasoning paths
    generated_ids = reasoning_model.generate(
        input_ids=inputs["input_ids"],
        attention_mask=inputs["attention_mask"],
        max_length=MAX_LENGTH,
        num_return_sequences=3,
        do_sample=True,
        top_p=0.9,
        temperature=0.8
    )
    
    best_reasoning = None
    best_score = -float('inf')
    
    # For each generated reasoning, use verification model to score
    for gen_ids in generated_ids:
        reasoning = reasoning_tokenizer.decode(gen_ids, skip_special_tokens=True)
        
        # Prepare verification input
        verification_input = qa_input + "\n\nReasoning: " + reasoning
        verification_inputs = verification_tokenizer(
            verification_input,
            max_length=MAX_LENGTH,
            padding="max_length",
            truncation=True,
            return_tensors="pt"
        ).to(DEVICE)
        
        # Get verification score
        with torch.no_grad():
            outputs = verification_model(**verification_inputs)
            scores = outputs.logits.squeeze()
            
            max_score = torch.max(scores).item()
            if max_score > best_score:
                best_score = max_score
                best_reasoning = reasoning
    
    # Step 2: Use QA model with best reasoning to get final answer
    qa_input_with_reasoning = qa_input + "\n\nReasoning: " + best_reasoning
    qa_inputs = qa_tokenizer(
        qa_input_with_reasoning,
        max_length=MAX_LENGTH,
        padding="max_length",
        truncation=True,
        return_tensors="pt"
    ).to(DEVICE)
    
    # Generate final answer
    qa_output_ids = qa_model.generate(
        input_ids=qa_inputs["input_ids"],
        attention_mask=qa_inputs["attention_mask"],
        max_length=10
    )
    
    predicted_answer = qa_tokenizer.decode(qa_output_ids[0], skip_special_tokens=True)
    
    # Clean up predicted answer
    predicted_answer = predicted_answer.strip().lower()
    if "yes" in predicted_answer:
        predicted_answer = "yes"
    elif "no" in predicted_answer:
        predicted_answer = "no"
    else:
        predicted_answer = "maybe"
    
    return {
        "question": question,
        "context": context,
        "reasoning": best_reasoning,
        "answer": predicted_answer
    }


def main():
    # Create necessary directories
    os.makedirs("/ssd_scratch/karan.p/models_1", exist_ok=True)
    os.makedirs("/ssd_scratch/karan.p/results_1", exist_ok=True)
    os.makedirs("./logs", exist_ok=True)
    
    print("Loading and preprocessing PubMedQA dataset...")
    train_df, eval_df, label_map = preprocess_pubmedqa()
    
    print(f"Dataset loaded. Training samples: {len(train_df)}, Evaluation samples: {len(eval_df)}")
    print(f"Label distribution in training: {train_df['final_decision'].value_counts()}")
    
    # Train the pipeline
    reasoning_model, reasoning_tokenizer, qa_model, qa_tokenizer, verification_model, verification_tokenizer = train_with_reasoning_enhancement(
        train_df, eval_df, label_map
    )
    
    # Evaluate the pipeline
    accuracy, report, rouge_scores = evaluate_pipeline(eval_df, reasoning_model, reasoning_tokenizer, qa_model, qa_tokenizer, verification_model, verification_tokenizer)
    
    # Example inference
    sample_question = eval_df.iloc[0]['question']
    sample_context = eval_df.iloc[0]['processed_context']
    
    result = inference_on_new_example(
        sample_question,
        sample_context,
        reasoning_model,
        reasoning_tokenizer,
        qa_model,
        qa_tokenizer,
        verification_model,
        verification_tokenizer
    )
    
    print("\nSample Inference:")
    print(f"Question: {result['question']}")
    print(f"Context: {result['context'][:100]}...")
    print(f"Generated Reasoning: {result['reasoning']}")
    print(f"Predicted Answer: {result['answer']}")
    print(f"Actual Answer: {eval_df.iloc[0]['final_decision']}")

if __name__ == "__main__":
    main()


# Remaining functions (create_synthetic_reasoning_data, train_with_reasoning_enhancement, 
# evaluate_pipeline, inference_on_new_example, main) remain the same as in previous correct version
# but use the improved extract_answer function below


