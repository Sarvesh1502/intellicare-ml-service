def attention_payload(weights):
    return [{"timestep": i, "weight": float(w)} for i, w in enumerate(weights)]
