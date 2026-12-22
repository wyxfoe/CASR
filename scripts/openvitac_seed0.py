"""Narrow the run list without changing the trainer or its source hash."""
import train_openvitac_native as trainer

if __name__=="__main__":
    trainer.SEEDS = (0,)
    trainer.main()
