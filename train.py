import csv
import os
import argparse

import torch
import torch.nn as nn
import torch.optim as optim

from models import get_model
from utils import get_dataloaders, train_one_epoch, evaluate


# -------------------------------------------------
# SAVE RESULTS — robust CSV writer
# -------------------------------------------------
def save_results(model_name, train_acc, val_acc, test_acc):
    results_file = "results/model_results.csv"
    os.makedirs("results", exist_ok=True)

    gap = round(train_acc - test_acc, 2)

    fieldnames = [
        "Model",
        "Train Accuracy",
        "Best Val Accuracy",
        "Test Accuracy",
        "Generalization Gap"
    ]

    # Read existing rows (if file exists and has content)
    existing_rows = []
    if os.path.isfile(results_file) and os.path.getsize(results_file) > 0:
        with open(results_file, "r", newline="") as f:
            reader = csv.DictReader(f)
            for row in reader:
                # Overwrite row if model already exists
                if row["Model"] != model_name:
                    existing_rows.append(row)

    # Add new row
    new_row = {
        "Model":                model_name,
        "Train Accuracy":       round(train_acc, 2),
        "Best Val Accuracy":    round(val_acc, 2),
        "Test Accuracy":        round(test_acc, 2),
        "Generalization Gap":   gap,
    }
    existing_rows.append(new_row)

    # Write everything back (always rewrites cleanly)
    with open(results_file, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(existing_rows)

    print(f"✅ Results saved → {results_file}")

    # Also save as Excel (.xlsx) using openpyxl
    try:
        import openpyxl
        from openpyxl.styles import Font, PatternFill, Alignment
        from openpyxl.utils import get_column_letter

        xlsx_file = "results/model_results.xlsx"

        wb = openpyxl.Workbook()
        ws = wb.active
        ws.title = "ASD Model Results"

        # Header styling
        header_fill = PatternFill("solid", fgColor="1F4E79")
        header_font = Font(bold=True, color="FFFFFF", size=11)

        for col_idx, name in enumerate(fieldnames, start=1):
            cell = ws.cell(row=1, column=col_idx, value=name)
            cell.fill = header_fill
            cell.font = header_font
            cell.alignment = Alignment(horizontal="center")

        # Data rows
        for row_idx, row in enumerate(existing_rows, start=2):
            values = [
                row["Model"],
                float(row["Train Accuracy"]),
                float(row["Best Val Accuracy"]),
                float(row["Test Accuracy"]),
                float(row["Generalization Gap"]),
            ]
            for col_idx, val in enumerate(values, start=1):
                cell = ws.cell(row=row_idx, column=col_idx, value=val)
                cell.alignment = Alignment(horizontal="center")

                # Highlight best Test Accuracy row in light green
                # (simple: color all data rows alternately)
                if row_idx % 2 == 0:
                    cell.fill = PatternFill("solid", fgColor="DDEEFF")

        # Auto column width
        for col_idx, name in enumerate(fieldnames, start=1):
            col_letter = get_column_letter(col_idx)
            ws.column_dimensions[col_letter].width = max(len(name) + 4, 18)

        wb.save(xlsx_file)
        print(f"✅ Excel saved   → {xlsx_file}")

    except ImportError:
        print("⚠️  openpyxl not installed — skipping Excel export.")
        print("   Run:  pip install openpyxl")


# -------------------------------------------------
# MAIN
# -------------------------------------------------
def main():
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Device: {device}")

    # ---------------- ARGS ----------------
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", type=str, required=True,
                        help="Model name: resnet18 | densenet121 | efficientnet_b1 | convnext_tiny | vit_b16")
    args = parser.parse_args()
    MODEL_NAME = args.model

    # ---------------- FOLDERS ----------------
    os.makedirs("weights", exist_ok=True)
    os.makedirs("results", exist_ok=True)
    os.makedirs("logs",    exist_ok=True)

    # ---------------- LOG ----------------
    log_path = f"logs/{MODEL_NAME}_training.log"
    log_file = open(log_path, "w", encoding="utf-8")

    def log(msg):
        print(msg)
        log_file.write(msg + "\n")

    # ---------------- DATA ----------------
    batch_size = 16 if MODEL_NAME == "vit_b16" else 32
    train_loader, val_loader, test_loader = get_dataloaders(batch_size)

    # ---------------- MODEL ----------------
    model = get_model(MODEL_NAME).to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=1e-4, weight_decay=1e-4)

    EPOCHS    = 25
    best_val  = 0.0
    best_train_acc = 0.0   # ← track train acc at best val epoch

    # ---------------- TRAIN LOOP ----------------
    for epoch in range(EPOCHS):

        train_loss, train_acc = train_one_epoch(
            model, train_loader, optimizer, criterion, device
        )
        val_acc = evaluate(model, val_loader, device)

        log(f"\nEpoch {epoch+1}/{EPOCHS}")
        log(f"  Train Loss : {train_loss:.4f}")
        log(f"  Train Acc  : {train_acc:.2f}%")
        log(f"  Val   Acc  : {val_acc:.2f}%")

        if val_acc > best_val:
            best_val       = val_acc
            best_train_acc = train_acc          # ← save matching train acc

            torch.save(
                model.state_dict(),
                f"weights/weights_{MODEL_NAME}.pth"
            )
            log("  ✅ Best model saved!")

    # ---------------- TEST ----------------
    log("\nLoading best model for final test...")
    model.load_state_dict(
        torch.load(f"weights/weights_{MODEL_NAME}.pth", map_location=device)
    )
    test_acc = evaluate(model, test_loader, device)

    log("\n" + "="*40)
    log(f"  Model          : {MODEL_NAME}")
    log(f"  Best Train Acc : {best_train_acc:.2f}%")
    log(f"  Best Val   Acc : {best_val:.2f}%")
    log(f"  Test       Acc : {test_acc:.2f}%")
    log(f"  Gen Gap        : {best_train_acc - test_acc:.2f}")
    log("="*40)

    # ---------------- SAVE RESULTS ----------------
    save_results(MODEL_NAME, best_train_acc, best_val, test_acc)

    log_file.close()

    # Free GPU memory
    del model
    torch.cuda.empty_cache()


# -------------------------------------------------
# Windows multiprocessing guard
# -------------------------------------------------
if __name__ == "__main__":
    main()