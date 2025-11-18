import os
import torch
import pandas as pd
import numpy as np
from datasets import load_dataset
from transformers import (
    AutoTokenizer,
    AutoModelForSequenceClassification,
    T5ForConditionalGeneration,
    Trainer,
    TrainingArguments,
    DataCollatorWithPadding,
    EvalPrediction,
    Seq2SeqTrainer,
    Seq2SeqTrainingArguments
)
from sklearn.model_selection import train_test_split
from datasets import load_dataset, DatasetDict
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import json
from tqdm import tqdm
import re
import evaluate
from torch.utils.data import Dataset

# Configuration
class Config:
    SEED = 42
    MODEL_NAME = "google/flan-t5-base"
    CLASSIFIER_MODEL = "dmis-lab/biobert-base-cased-v1.2"
    MAX_LENGTH = 512
    BATCH_SIZE = 2
    LEARNING_RATE = 2e-5
    EPOCHS = 3
    WARMUP_RATIO = 0.1
    WEIGHT_DECAY = 0.01
    REASONING_MODEL_PATH = "/ssd_scratch/karan.p/reasoning_model"
    CLASSIFIER_MODEL_PATH = "/ssd_scratch/karan.p/classifier_model"

config = Config()

# Set seed for reproducibility
def set_seed(seed):
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    np.random.seed(seed)

set_seed(config.SEED)

# Load PubMedQA dataset
def load_pubmedqa():
    return load_dataset("qiaojin/PubMedQA", "pqa_labeled")

class ReasoningDataset(Dataset):
    def __init__(self, data):
        self.data = data
        
    def __len__(self):
        return len(self.data)
    
    def __getitem__(self, idx):
        return self.data[idx]

# Custom Trainer for reasoning generation with metrics
class ReasoningTrainer(Seq2SeqTrainer):
    def __init__(self, *args, tokenizer=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.tokenizer = tokenizer
        self.rouge = evaluate.load("rouge")
        self.bleu = evaluate.load("bleu")
        self.bertscore = evaluate.load("bertscore")

    def evaluate(self, eval_dataset=None, ignore_keys=None, metric_key_prefix="eval"):
        if eval_dataset is None or len(eval_dataset) == 0:
            return {}
        eval_result = super().evaluate(eval_dataset, ignore_keys, metric_key_prefix)
        
        # Generate predictions
        predictions, labels = self.predict(eval_dataset)
        predictions = np.where(predictions != -100, predictions, self.tokenizer.pad_token_id)
        decoded_preds = self.tokenizer.batch_decode(predictions, skip_special_tokens=True)
        
        # Decode labels
        labels = np.where(labels != -100, labels, self.tokenizer.pad_token_id)
        decoded_labels = self.tokenizer.batch_decode(labels, skip_special_tokens=True)

        # Calculate metrics
        rouge_metrics = self.rouge.compute(
            predictions=decoded_preds,
            references=decoded_labels,
            use_stemmer=True
        )
        bleu_metrics = self.bleu.compute(
            predictions=decoded_preds,
            references=[[ref] for ref in decoded_labels]
        )
        bert_metrics = self.bertscore.compute(
            predictions=decoded_preds,
            references=decoded_labels,
            lang="en",
            device="cuda" if torch.cuda.is_available() else "cpu"
        )

        # Add metrics to evaluation results
        eval_result.update({
            f"{metric_key_prefix}_rouge1": rouge_metrics["rouge1"],
            f"{metric_key_prefix}_rouge2": rouge_metrics["rouge2"],
            f"{metric_key_prefix}_rougeL": rouge_metrics["rougeL"],
            f"{metric_key_prefix}_bleu": bleu_metrics["bleu"],
            f"{metric_key_prefix}_bertscore_f1": np.mean(bert_metrics["f1"]),
        })

        return eval_result

# Data preprocessing
class ReasoningDataProcessor:
    def __init__(self, tokenizer, max_length=512):
        self.tokenizer = tokenizer
        self.max_length = max_length

    def prepare_reasoning_data(self, dataset):
        processed_data = []
        for sample in dataset:
            context_text = " ".join(sample["context"]["contexts"])
            input_text = f"Question: {sample['question']} Context: {context_text}"
            output_text = f"{sample['long_answer']} Therefore, the answer is {sample['final_decision']}."
            processed_data.append({
                "input": input_text,
                "output": output_text,
                "id": sample.get("pubid", ""),
                "question": sample["question"],
                "context": context_text,
                "long_answer": sample["long_answer"],
                "final_decision": sample["final_decision"]
            })
        return processed_data

    def prepare_classification_data(self, dataset):
        processed_data = []
        for sample in dataset:
            context_text = (sample["context"])
            input_text = f"Question: {sample['question']} Context: {context_text} Reasoning: {sample['long_answer']}"
            processed_data.append({
                "input": input_text,
                "label": sample["final_decision"],
                "id": sample.get("pubid", ""),
            })
        return processed_data

    def tokenize_reasoning_data(self, examples):
        model_inputs = self.tokenizer(
            examples["input"],
            max_length=self.max_length,
            padding="max_length",
            truncation=True
        )
        with self.tokenizer.as_target_tokenizer():
            labels = self.tokenizer(
                examples["output"],
                max_length=self.max_length,
                padding="max_length",
                truncation=True
            )
        model_inputs["labels"] = labels["input_ids"]
        return model_inputs

    def tokenize_classification_data(self, examples):
        return self.tokenizer(
            examples["input"],
            max_length=self.max_length,
            padding="max_length",
            truncation=True
        )

# Reasoning Generator
class ReasoningGenerator:
    def __init__(self, model_name, tokenizer=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name) if tokenizer is None else tokenizer
        self.model = T5ForConditionalGeneration.from_pretrained(model_name).to(self.device)

    def train(self, train_dataset, val_dataset=None):
        training_args = Seq2SeqTrainingArguments(
            output_dir=config.REASONING_MODEL_PATH,
            predict_with_generate=True,  # Now properly supported
            num_train_epochs=config.EPOCHS,
            per_device_train_batch_size=config.BATCH_SIZE,
            per_device_eval_batch_size=config.BATCH_SIZE,
            warmup_ratio=config.WARMUP_RATIO,
            weight_decay=config.WEIGHT_DECAY,
            logging_dir="./logs",
            logging_steps=100,
            evaluation_strategy="epoch" if val_dataset else "no",
            save_strategy="epoch",
            load_best_model_at_end=True if val_dataset else False,
            learning_rate=config.LEARNING_RATE,
        )

        trainer = ReasoningTrainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            tokenizer=self.tokenizer,
        )
        trainer.train()
        trainer.save_model(config.REASONING_MODEL_PATH)

    def generate_reasoning(self, question, context, max_length=150):
        input_text = f"Question: {question} Context: {context}"
        inputs = self.tokenizer(input_text, return_tensors="pt", max_length=config.MAX_LENGTH, truncation=True).to(self.device)
        with torch.no_grad():
            outputs = self.model.generate(
                input_ids=inputs["input_ids"],
                attention_mask=inputs["attention_mask"],
                max_length=max_length,
                num_beams=4,
                early_stopping=True
            )
        return self.tokenizer.decode(outputs[0], skip_special_tokens=True)

    def extract_final_answer(self, reasoning):
        if re.search(r"answer is yes|therefore,?\s+yes", reasoning, re.I):
            return "yes"
        elif re.search(r"answer is no|therefore,?\s+no", reasoning, re.I):
            return "no"
        elif re.search(r"answer is maybe|therefore,?\s+maybe", reasoning, re.I):
            return "maybe"
        return "maybe"

# Answer Classifier
class AnswerClassifier:
    def __init__(self, model_name, tokenizer=None):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.tokenizer = AutoTokenizer.from_pretrained(model_name) if tokenizer is None else tokenizer
        self.model = AutoModelForSequenceClassification.from_pretrained(
            model_name,
            num_labels=3
        ).to(self.device)
        self.label_map = {"yes": 0, "no": 1, "maybe": 2}

    def train(self, train_dataset, val_dataset=None):
        def compute_metrics(p: EvalPrediction):
            preds = np.argmax(p.predictions, axis=1)
            return {
                "accuracy": accuracy_score(p.label_ids, preds),
                "f1_macro": f1_score(p.label_ids, preds, average="macro"),
            }

        training_args = TrainingArguments(
            output_dir=config.CLASSIFIER_MODEL_PATH,
            num_train_epochs=config.EPOCHS,
            per_device_train_batch_size=config.BATCH_SIZE,
            per_device_eval_batch_size=config.BATCH_SIZE,
            warmup_ratio=config.WARMUP_RATIO,
            weight_decay=config.WEIGHT_DECAY,
            logging_dir="./logs",
            logging_steps=100,
            evaluation_strategy="epoch" if val_dataset else "no",
            save_strategy="epoch",
            load_best_model_at_end=True if val_dataset else False,
            learning_rate=config.LEARNING_RATE,
        )

        trainer = Trainer(
            model=self.model,
            args=training_args,
            train_dataset=train_dataset,
            eval_dataset=val_dataset,
            tokenizer=self.tokenizer,
            compute_metrics=compute_metrics
        )
        trainer.train()
        trainer.save_model(config.CLASSIFIER_MODEL_PATH)

    def predict(self, question, context, reasoning):
        input_text = f"Question: {question} Context: {context} Reasoning: {reasoning}"
        inputs = self.tokenizer(input_text, return_tensors="pt", max_length=config.MAX_LENGTH, truncation=True).to(self.device)
        with torch.no_grad():
            outputs = self.model(**inputs)
            probs = torch.nn.functional.softmax(outputs.logits, dim=-1)
        return probs.argmax().item(), probs.cpu().numpy()[0]

# Pipeline
class MedicalReasoningPipeline:
    def __init__(self):
        self.reasoning_generator = self._load_reasoning_model()
        self.answer_classifier = self._load_classifier_model()
        self.id2label = {0: "yes", 1: "no", 2: "maybe"}

    def _load_reasoning_model(self):
        if os.path.exists(config.REASONING_MODEL_PATH):
            tokenizer = AutoTokenizer.from_pretrained(config.MODEL_NAME)
            return ReasoningGenerator(config.MODEL_NAME, tokenizer)
        return ReasoningGenerator(config.MODEL_NAME)

    def _load_classifier_model(self):
        if os.path.exists(config.CLASSIFIER_MODEL_PATH):
            tokenizer = AutoTokenizer.from_pretrained(config.CLASSIFIER_MODEL)
            return AnswerClassifier(config.CLASSIFIER_MODEL, tokenizer)
        return AnswerClassifier(config.CLASSIFIER_MODEL)

    def train(self, dataset):
        # Process data
        processor = ReasoningDataProcessor(self.reasoning_generator.tokenizer)
        reasoning_data = processor.prepare_reasoning_data(dataset["train"])
        
        # Split and prepare datasets
        train_data, val_data = train_test_split(reasoning_data, test_size=0.1, random_state=config.SEED)
        
        # Tokenize datasets
        def tokenize_fn(ex):
            return processor.tokenize_reasoning_data({"input": [ex["input"]], "output": [ex["output"]]})
            
        train_dataset = [tokenize_fn(d) for d in train_data]
        val_dataset = [tokenize_fn(d) for d in val_data] if val_data else []
        
        # Convert to proper dataset format
        train_dataset = ReasoningDataset([
            {
                "input_ids": item["input_ids"][0],
                "attention_mask": item["attention_mask"][0],
                "labels": item["labels"][0]
            }
            for item in train_dataset
        ])
        
        val_dataset = ReasoningDataset([
            {
                "input_ids": item["input_ids"][0],
                "attention_mask": item["attention_mask"][0],
                "labels": item["labels"][0]
            }
            for item in val_dataset
        ]) if val_dataset else None
        
        # Train reasoning model
        print("Training reasoning model...")
        self.reasoning_generator.train(train_dataset, None)

        # Train classifier
        clf_data = processor.prepare_classification_data(reasoning_data)
        clf_processor = ReasoningDataProcessor(self.answer_classifier.tokenizer)
        clf_train, clf_val = train_test_split(clf_data, test_size=0.1, random_state=config.SEED)
        clf_train = [{"input_ids": clf_processor.tokenize_classification_data({"input": [d["input"]]})["input_ids"][0], 
                     "attention_mask": clf_processor.tokenize_classification_data({"input": [d["input"]]})["attention_mask"][0],
                     "label": self.label_to_id(d["label"])} for d in clf_train]
        clf_val = [{"input_ids": clf_processor.tokenize_classification_data({"input": [d["input"]]})["input_ids"][0], 
                   "attention_mask": clf_processor.tokenize_classification_data({"input": [d["input"]]})["attention_mask"][0],
                   "label": self.label_to_id(d["label"])} for d in clf_val]
        print("Training classifier...")
        self.answer_classifier.train(clf_train, clf_val)

    def label_to_id(self, label):
        return self.answer_classifier.label_map[label.lower()]

    def predict(self, question, context):
        reasoning = self.reasoning_generator.generate_reasoning(question, context)
        pred_id, probs = self.answer_classifier.predict(question, context, reasoning)
        return {
            "question": question,
            "reasoning": reasoning,
            "answer": self.id2label[pred_id],
            "confidence": {self.id2label[i]: float(probs[i]) for i in range(3)}
        }

    def evaluate(self, test_data):
        rouge = evaluate.load("rouge")
        bleu = evaluate.load("bleu")
        bertscore = evaluate.load("bertscore")
        
        predictions, references = [], []
        correct = 0
        total = 0
        
        for sample in tqdm(test_data):
            context = " ".join(sample["context"]["contexts"])
            result = self.predict(sample["question"], context)
            
            predictions.append(result["reasoning"])
            references.append(sample["long_answer"])
            
            if result["answer"] == sample["final_decision"]:
                correct += 1
            total += 1
        
        metrics = {
            "final_accuracy": correct / total,
            "rouge": rouge.compute(predictions=predictions, references=references),
            "bleu": bleu.compute(predictions=predictions, references=[[r] for r in references]),
            "bertscore": bertscore.compute(predictions=predictions, references=references, lang="en")
        }
        
        print(f"Final Answer Accuracy: {metrics['final_accuracy']:.4f}")
        print(f"ROUGE: {metrics['rouge']}")
        print(f"BLEU: {metrics['bleu']['bleu']:.4f}")
        print(f"BERTScore F1: {np.mean(metrics['bertscore']['f1']):.4f}")
        
        return metrics

# Main execution
def main():
    dataset = load_pubmedqa()
    train_val_split = dataset["train"].train_test_split(test_size=0.2, seed=42)
    dataset = DatasetDict({
        "train": train_val_split["train"],
        "validation": train_val_split["test"]  # Renamed
    })
    pipeline = MedicalReasoningPipeline()
    
    print("Training pipeline...")
    pipeline.train(dataset)
    
    print("Evaluating...")
    test_data = dataset["validation"]
    metrics = pipeline.evaluate(test_data)
    
    print("\nSample prediction:")
    sample = test_data[0]
    prediction = pipeline.predict(sample["question"], " ".join(sample["context"]["contexts"]))
    print(f"Question: {prediction['question']}")
    print(f"Generated Reasoning: {prediction['reasoning']}")
    print(f"Predicted Answer: {prediction['answer']} (True: {sample['final_decision']})")
    print(f"Confidence: {prediction['confidence']}")

if __name__ == "__main__":
    main()