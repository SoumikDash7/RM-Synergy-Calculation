import pandas as pd
import numpy as np

def generate_synthetic_dataset(num_obs=100, seed=1234):
    """
    Generates a synthetic dataset for testing the synergy analysis workflow.
    Contains:
    - Awareness (dependent variable)
    - Week (non-model indexing variable)
    - 14 independent variables
    """
    np.random.seed(seed)
    
    # 14 independent variables with varying distributions and relations
    ind_vars = [
        "YTCTV", "DigDisplay", "DigOOH", "DigYTNONCTV", "SocialPaid", 
        "Radio", "Print", "OOH", "Cinema", "TVLinear", 
        "SearchPaid", "Influencers", "EmailMarketing", "DirectMail"
    ]
    
    data = {}
    data["Week"] = np.arange(1, num_obs + 1)
    
    # Generate independent variables
    for var in ind_vars:
        # Most marketing variables are non-negative
        data[var] = np.random.lognormal(mean=2.0, sigma=0.8, size=num_obs)
        
    # Generate dependent variable (Awareness) as a function of the independent variables and some synergy
    # Let's define the true relation
    # Awareness = 50 + 0.5 * YTCTV + 0.8 * DigDisplay + 1.2 * (YTCTV * DigDisplay) / 100 + noise
    # We will build a complex linear combination of a few variables to make it look realistic
    y = 50.0 + 0.3 * data["YTCTV"] + 0.5 * data["DigDisplay"] + 0.2 * data["DigOOH"]
    # Add interaction effect between YTCTV and DigDisplay
    y += 0.05 * (data["YTCTV"] * data["DigDisplay"])
    # Add noise
    y += np.random.normal(loc=0.0, scale=10.0, size=num_obs)
    
    # Ensure Awareness is non-negative and positive
    data["Awareness"] = np.clip(y, 10.0, None)
    
    df = pd.DataFrame(data)
    return df
