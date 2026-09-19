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
    parser.add_argument('--prune_amount', type=float, default=0.0, help='Fraction of weights to prune (e.g. 0.3 for 30%)')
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

    import torch.nn.utils.prune as prune

    # --- RESUME & PRUNING LOGIC ---
    is_pruned = False
    if args.resume and os.path.exists(args.resume):
        print(f"Resuming training from {args.resume}...")
        state = torch.load(args.resume, map_location=device)
        is_pruned = any('weight_mask' in k for k in state.keys())
        
        if is_pruned:
            print("Detected pruned checkpoint. Applying dummy hooks to match state_dict keys...")
            for name, module in model.named_modules():
                if isinstance(module, torch.nn.Conv2d):
                    if 'conv1.' not in name and 'conv18.' not in name:
                        prune.l1_unstructured(module, name='weight', amount=0.0)
        
        model.load_state_dict(state)

    if args.prune_amount > 0 and not is_pruned:
        print(f"Applying Global L1 Unstructured Pruning: removing {args.prune_amount*100}% of weights globally...")
        parameters_to_prune = []
        for name, module in model.named_modules():
            if isinstance(module, torch.nn.Conv2d):
                if 'conv1.' not in name and 'conv18.' not in name:
                    parameters_to_prune.append((module, 'weight'))
        prune.global_unstructured(
            parameters_to_prune,
            pruning_method=prune.L1Unstructured,
            amount=args.prune_amount
        )
        print("Global pruning applied! Mask is active. Ready to fine-tune the sparse model.")
    elif is_pruned:
        print("Model is already pruned (loaded from checkpoint). Continuing fine-tuning.")
    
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
                torch.save(model.state_dict(), model_best_path)           
            torch.save(model.state_dict(), model_last_path)
