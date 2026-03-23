from __future__ import unicode_literals, print_function
import logging
import argparse
from model_trainer import ModelTrainer, MODEL_CANDIDATES
from settings import DATASET_FILENAME, MODEL_FILENAME, TRAINING_REPORT_FILENAME

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger('training')


def parse_args():
    parser = argparse.ArgumentParser(description='Train fraud detection models')
    parser.add_argument(
        '--models', '-m',
        nargs='+',
        choices=list(MODEL_CANDIDATES.keys()),
        default=list(MODEL_CANDIDATES.keys()),
        help='Models to train (default: all)'
    )
    parser.add_argument(
        '--no-grid-search',
        action='store_true',
        help='Skip grid search and use default parameters'
    )
    parser.add_argument(
        '--metric',
        default='pr_auc',
        choices=['pr_auc', 'roc_auc', 'f1', 'recall'],
        help='Metric for selecting best model (default: pr_auc)'
    )
    parser.add_argument(
        '--single-model',
        choices=list(MODEL_CANDIDATES.keys()),
        help='Train only a single model (skip comparison)'
    )
    return parser.parse_args()


def main():
    args = parse_args()
    
    trainer = ModelTrainer(
        dataset_filename=DATASET_FILENAME,
        model_filename=MODEL_FILENAME,
        training_report_filename=TRAINING_REPORT_FILENAME
    )
    
    logger.info("Loading and splitting dataset...")
    trainer.load_and_split_data()
    
    if args.single_model:
        logger.info("Training single model: %s", args.single_model)
        result, model = trainer.train_single_model(
            args.single_model,
            perform_grid_search=not args.no_grid_search
        )
        trainer.best_model_name = args.single_model
    else:
        logger.info("Training models: %s", args.models)
        trained_models = trainer.train_all_models(
            model_keys=args.models,
            perform_grid_search=not args.no_grid_search
        )
        
        logger.info("Selecting best model based on %s...", args.metric)
        best_key, best_score = trainer.select_best_model(metric=args.metric)
        model = trained_models[best_key]
    
    logger.info("Saving best model...")
    trainer.save_best_model(model)
    
    logger.info("Generating training report...")
    report = trainer.generate_training_report()
    
    trainer.print_comparison_summary()
    
    logger.info("Training completed successfully!")
    logger.info("Best model: %s", trainer.best_model_name)
    
    return report


if __name__ == "__main__":
    main()
