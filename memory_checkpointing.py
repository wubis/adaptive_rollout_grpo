"""Activation recomputation for the unchanged dropout-free GRPO update."""
import torch


def enable(model):
    if any(isinstance(m,torch.nn.Dropout) and m.p for m in model.modules()):
        raise ValueError('Train/eval parity requires zero dropout')
    if getattr(model.config,'attention_dropout',0):
        raise ValueError('Attention dropout must stay zero')
    model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={'use_reentrant':False})
    if not model.is_gradient_checkpointing:
        raise ValueError('Model did not enable activation checkpointing')


def update(model,groups,metrics,optimizer, *, group_size=8, response_logps=None):
    from smoke_fixed8 import update_policy
    if not model.is_gradient_checkpointing:
        raise ValueError('Activation checkpointing is required for this execution profile')
    previous=model.training
    try:
        model.train()
        update_policy(model,groups,metrics,optimizer=optimizer,require_mixed=False,group_size=group_size, response_logps=response_logps)
    finally:
        model.train(previous)
