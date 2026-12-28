"""One command from a model, a framework, a load and a goal to what is kept of what AKLR could take over.

    python3 -m discover.flow --config flow.json --out RUN [--resume [--allow-new-programs] [--redo STAGE[:ITEM]]]
    python3 -m discover.flow --rehearse --out RUN [--break STAGE:FAULT]

interface.py says what a stage is, engine.py what a resumed run does again, stages/ holds one module a stage.
"""
