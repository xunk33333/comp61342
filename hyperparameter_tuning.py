import itertools
import numpy as np
import torch
import yaml
import json
import os
from datetime import datetime
from tqdm import tqdm

from model import create_model
from data_loader import create_data_loaders, load_config, set_random_seed
from train import Trainer


class HyperparameterTuner:
    """Hyperparameter tuner"""
    
    def __init__(self, config_path='config.yaml', data_dir='../iCubWorld28_128x128'):
        """
        Initialize hyperparameter tuner
        
        Args:
            config_path: Configuration file path
            data_dir: Dataset directory
        """
        self.config = load_config(config_path)
        self.data_dir = data_dir
        self.results = []
        self.best_result = None
        
        # Create results save directory
        self.results_dir = 'hyperparameter_results'
        os.makedirs(self.results_dir, exist_ok=True)
        
        print("Hyperparameter tuner initialized")
        print(f"Results will be saved to: {self.results_dir}")
    
    def generate_hyperparameter_combinations(self):
        """Generate hyperparameter combinations"""
        search_space = self.config['hyperparameter_search']
        
        # Get all hyperparameter combinations
        param_names = []
        param_values = []
        
        if 'learning_rates' in search_space:
            param_names.append('learning_rate')
            param_values.append(search_space['learning_rates'])
        
        if 'batch_sizes' in search_space:
            param_names.append('batch_size')
            param_values.append(search_space['batch_sizes'])
        
        if 'conv_channels_options' in search_space:
            param_names.append('conv_channels')
            param_values.append(search_space['conv_channels_options'])
        
        if 'dropout_rates' in search_space:
            param_names.append('dropout_rate')
            param_values.append(search_space['dropout_rates'])
        
        if 'optimizers' in search_space:
            param_names.append('optimizer')
            param_values.append(search_space['optimizers'])
        
        # Generate all combinations
        combinations = list(itertools.product(*param_values))
        
        print(f"Generated {len(combinations)} hyperparameter combinations")
        return param_names, combinations
    
    def create_config_from_combination(self, param_names, combination):
        """Create configuration from hyperparameter combination"""
        # Deep copy original configuration
        import copy
        new_config = copy.deepcopy(self.config)
        
        # Update hyperparameters
        for name, value in zip(param_names, combination):
            if name == 'learning_rate':
                new_config['training']['learning_rate'] = value
            elif name == 'batch_size':
                new_config['training']['batch_size'] = value
                new_config['data']['batch_size'] = value
            elif name == 'conv_channels':
                new_config['model']['conv_channels'] = value
            elif name == 'dropout_rate':
                new_config['model']['dropout_rate'] = value
            elif name == 'optimizer':
                new_config['training']['optimizer'] = value
        
        return new_config
    
    def evaluate_combination(self, param_names, combination, device='cpu', num_epochs=5):
        """Evaluate single hyperparameter combination"""
        # Create configuration
        config = self.create_config_from_combination(param_names, combination)
        
        # Create data loaders
        train_loader, val_loader, _ = create_data_loaders(config, self.data_dir)
        
        # Create model
        model = create_model(config, 'simple')
        model = model.to(device)
        
        # Create trainer
        trainer = Trainer(config, model, device, save_dir='temp_checkpoints')
        
        # Train for a few epochs for evaluation
        history = trainer.train(train_loader, val_loader, num_epochs)
        
        # Get best validation accuracy
        best_val_acc = max(history['val_acc'])
        final_val_acc = history['val_acc'][-1]
        final_train_acc = history['train_acc'][-1]
        
        # Clean up temporary checkpoints
        import shutil
        if os.path.exists('temp_checkpoints'):
            shutil.rmtree('temp_checkpoints')
        
        # Create result dictionary
        result = {
            'hyperparameters': dict(zip(param_names, combination)),
            'best_val_accuracy': best_val_acc,
            'final_val_accuracy': final_val_acc,
            'final_train_accuracy': final_train_acc,
            'training_history': history,
            'timestamp': datetime.now().isoformat()
        }
        
        return result
    
    def grid_search(self, device=None, max_combinations=None, num_epochs=5):
        """Execute grid search"""
        if device is None:
            device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        
        print(f"Starting grid search on device: {device}")
        print(f"Using {num_epochs} epochs per combination for evaluation")
        
        # Set random seed for reproducibility
        seed = self.config['training'].get('random_seed', 42)
        set_random_seed(seed)
        
        # Generate hyperparameter combinations
        param_names, combinations = self.generate_hyperparameter_combinations()
        
        # Limit number of combinations (if specified)
        if max_combinations and len(combinations) > max_combinations:
            print(f"Limiting to {max_combinations} combinations (random selection)")
            indices = np.random.choice(len(combinations), max_combinations, replace=False)
            combinations = [combinations[i] for i in indices]
        
        # Evaluate each combination
        for i, combination in enumerate(tqdm(combinations, desc="Grid Search")):
            print(f"\nEvaluating combination {i+1}/{len(combinations)}")
            print(f"Parameters: {dict(zip(param_names, combination))}")
            
            try:
                result = self.evaluate_combination(param_names, combination, device, num_epochs)
                self.results.append(result)
                
                # Update best result
                if self.best_result is None or result['best_val_accuracy'] > self.best_result['best_val_accuracy']:
                    self.best_result = result
                    print(f"New best result: {result['best_val_accuracy']:.2f}%")
                
                # Periodically save results
                if (i + 1) % 5 == 0:
                    self.save_results()
                    
            except Exception as e:
                print(f"Error evaluating combination {combination}: {e}")
                import traceback
                traceback.print_exc()
        
        # Save final results
        self.save_results()
        
        return self.results, self.best_result
    
    def save_results(self):
        """Save tuning results"""
        # Save all results
        results_file = os.path.join(self.results_dir, 'all_results.json')
        with open(results_file, 'w', encoding='utf-8') as f:
            # Convert non-serializable objects
            serializable_results = []
            for result in self.results:
                serializable_result = {
                    'hyperparameters': result['hyperparameters'],
                    'best_val_accuracy': result['best_val_accuracy'],
                    'final_val_accuracy': result['final_val_accuracy'],
                    'final_train_accuracy': result['final_train_accuracy'],
                    'timestamp': result['timestamp']
                }
                serializable_results.append(serializable_result)
            
            json.dump(serializable_results, f, indent=2, ensure_ascii=False)
        
        # Save best result
        if self.best_result:
            best_file = os.path.join(self.results_dir, 'best_result.json')
            with open(best_file, 'w', encoding='utf-8') as f:
                best_serializable = {
                    'hyperparameters': self.best_result['hyperparameters'],
                    'best_val_accuracy': self.best_result['best_val_accuracy'],
                    'final_val_accuracy': self.best_result['final_val_accuracy'],
                    'final_train_accuracy': self.best_result['final_train_accuracy'],
                    'timestamp': self.best_result['timestamp']
                }
                json.dump(best_serializable, f, indent=2, ensure_ascii=False)
        
        print(f"Results saved to {self.results_dir}")
    
    def analyze_results(self):
        """Analyze tuning results"""
        if not self.results:
            print("No results to analyze. Run grid_search first.")
            return
        
        print("\n" + "="*60)
        print("Hyperparameter Tuning Analysis")
        print("="*60)
        
        # Sort by best validation accuracy
        sorted_results = sorted(self.results, key=lambda x: x['best_val_accuracy'], reverse=True)
        
        # Print top 5 results
        print("\nTop 5 Hyperparameter Combinations:")
        print("-" * 60)
        for i, result in enumerate(sorted_results[:5]):
            print(f"\n#{i+1}: Best Val Accuracy: {result['best_val_accuracy']:.2f}%")
            for param, value in result['hyperparameters'].items():
                print(f"  {param}: {value}")
        
        # Analyze impact of each hyperparameter
        print("\n" + "="*60)
        print("Hyperparameter Impact Analysis:")
        print("="*60)
        
        # Group analysis by hyperparameter
        param_impact = {}
        for result in self.results:
            for param, value in result['hyperparameters'].items():
                if param not in param_impact:
                    param_impact[param] = {}
                
                value_str = str(value)
                if value_str not in param_impact[param]:
                    param_impact[param][value_str] = []
                
                param_impact[param][value_str].append(result['best_val_accuracy'])
        
        # Print impact of each hyperparameter
        for param, values_dict in param_impact.items():
            print(f"\n{param}:")
            for value_str, accuracies in values_dict.items():
                avg_acc = np.mean(accuracies)
                std_acc = np.std(accuracies)
                print(f"  {value_str}: {avg_acc:.2f}% ± {std_acc:.2f}% (n={len(accuracies)})")
        
        return sorted_results


def run_hyperparameter_tuning(config_path='config.yaml', 
                             data_dir='../iCubWorld28_128x128',
                             max_combinations=10,
                             num_epochs=5):
    """Main function to run hyperparameter tuning"""
    print("Starting hyperparameter tuning...")
    print(f"Max combinations to evaluate: {max_combinations}")
    print(f"Epochs per combination: {num_epochs}")
    
    # Create tuner
    tuner = HyperparameterTuner(config_path, data_dir)
    
    # Run grid search
    results, best_result = tuner.grid_search(
        device='cpu',  # Use CPU during tuning to save resources
        max_combinations=max_combinations,
        num_epochs=num_epochs
    )
    
    # Analyze results
    sorted_results = tuner.analyze_results()
    
    # Print best result
    if best_result:
        print("\n" + "="*60)
        print("BEST HYPERPARAMETER COMBINATION:")
        print("="*60)
        print(f"Best Validation Accuracy: {best_result['best_val_accuracy']:.2f}%")
        print("\nHyperparameters:")
        for param, value in best_result['hyperparameters'].items():
            print(f"  {param}: {value}")
    
    return tuner, sorted_results, best_result


if __name__ == "__main__":
    # Test hyperparameter tuning
    print("Testing hyperparameter tuning...")
    
    try:
        tuner, sorted_results, best_result = run_hyperparameter_tuning(
            config_path='config.yaml',
            data_dir='../iCubWorld28_128x128',
            max_combinations=6,  # Use small number of combinations for testing
            num_epochs=30  # Use small number of epochs for testing
        )
        
        print("\nHyperparameter tuning completed successfully!")
        
    except Exception as e:
        print(f"Error during hyperparameter tuning: {e}")
        import traceback
        traceback.print_exc()
