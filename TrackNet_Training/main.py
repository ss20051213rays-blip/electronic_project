from model import BallTrackerNet
import torch
from datasets import trackNetDataset
import torch.optim as optim
import os
from tensorboardX import SummaryWriter
from general import train, validate
import argparse

if __name__ == '__main__':

    parser = argparse.ArgumentParser()
    parser.add_argument('--batch_size', type=int, default=2, help='batch size')
    parser.add_argument('--exp_id', type=str, default='default', help='path to saving results')
    parser.add_argument('--num_epochs', type=int, default=500, help='total training epochs')
    parser.add_argument('--lr', type=float, default=1.0, help='learning rate')
    parser.add_argument('--val_intervals', type=int, default=5, help='number of epochs to run validation')
    parser.add_argument('--steps_per_epoch', type=int, default=200, help='number of steps per one epoch')
    parser.add_argument('--resume', type=str, default='', help='path to .pt file to resume training from')
    parser.add_argument('--structured_prune', type=float, default=0.0, help='Fraction of channels to physically prune (e.g. 0.3 for 30%)')
    args = parser.parse_args()
    
    train_dataset = trackNetDataset('train')
    train_loader = torch.utils.data.DataLoader(
        train_dataset,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=1,
        pin_memory=True
    )
    
    val_dataset = trackNetDataset('val')
    val_loader = torch.utils.data.DataLoader(
        val_dataset,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=1,
        pin_memory=True
    )    
    
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    model = BallTrackerNet().to(device)

    is_structured_pruned = False

    if args.resume and os.path.exists(args.resume):
        print(f"Resuming training from {args.resume}...")
        state = torch.load(args.resume, map_location=device)
        
        # Check if the loaded object is an entire model (structured pruning) or just state_dict
        if isinstance(state, torch.nn.Module):
            model = state
            is_structured_pruned = True
            print("Loaded physically pruned model architecture and weights.")
        else:
            model.load_state_dict(state)

    if args.structured_prune > 0 and not is_structured_pruned:
        print(f"Applying True Structured Pruning: removing {args.structured_prune*100}% of channels globally...")
        try:
            import torch_pruning as tp
        except ImportError:
            print("[Error] torch-pruning is not installed. Please install it to use structured pruning.")
            import sys; sys.exit(1)
            
        example_inputs = torch.randn(1, 9, 360, 640).to(device)
        imp = tp.importance.MagnitudeImportance(p=2)
        
        ignored_layers = []
        for m in model.modules():
            # Don't prune the final classification output layer
            if isinstance(m, torch.nn.Conv2d) and m.out_channels == 256 and m.in_channels == 64:
                ignored_layers.append(m)
                
        pruner = tp.pruner.MagnitudePruner(
            model,
            example_inputs,
            importance=imp,
            ch_sparsity=args.structured_prune,
            ignored_layers=ignored_layers,
        )
        
        # Perform structured pruning
        pruner.step()
        print("Structured pruning complete! Model architecture physically shrunk. Ready for Fine-tuning.")
        is_structured_pruned = True
    
    exps_path = './exps/{}'.format(args.exp_id)
    tb_path = os.path.join(exps_path, 'plots')
    if not os.path.exists(tb_path):
        os.makedirs(tb_path)
    log_writer = SummaryWriter(tb_path)
    model_last_path = os.path.join(exps_path, 'model_last.pt')
    model_best_path = os.path.join(exps_path, 'model_best.pt')

    optimizer = optim.Adadelta(model.parameters(), lr=args.lr)
    val_best_metric = 0

    for epoch in range(args.num_epochs):
        train_loss = train(model, train_loader, optimizer, device, epoch, args.steps_per_epoch)
        print('train loss = {}'.format(train_loss))
        log_writer.add_scalar('Train/training_loss', train_loss, epoch)
        log_writer.add_scalar('Train/lr', optimizer.param_groups[0]['lr'], epoch)

        if (epoch > 0) & (epoch % args.val_intervals == 0):
            val_loss, precision, recall, f1 = validate(model, val_loader, device, epoch)
            print('val loss = {}'.format(val_loss))
            log_writer.add_scalar('Val/loss', val_loss, epoch)
            log_writer.add_scalar('Val/precision', precision, epoch)
            log_writer.add_scalar('Val/recall', recall, epoch)
            log_writer.add_scalar('Val/f1', f1, epoch)
            if f1 > val_best_metric:
                val_best_metric = f1
                if is_structured_pruned:
                    torch.save(model, model_best_path)
                else:
                    torch.save(model.state_dict(), model_best_path)           
            
            if is_structured_pruned:
                torch.save(model, model_last_path)
            else:
                torch.save(model.state_dict(), model_last_path)
