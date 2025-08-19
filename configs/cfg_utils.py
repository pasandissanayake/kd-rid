from munch import Munch, munchify
import yaml

def parse_config(cfg_file:str=None, cfg_dict:dict=None):
    if cfg_file is not None:
        try:
            with open(cfg_file, 'r') as file:
                data = yaml.safe_load(file)
            cfg = munchify(data)
            return cfg
        except FileNotFoundError:
            print("Error: config.yaml not found.")
        except yaml.YAMLError as e:
            print(f"Error parsing YAML file: {e}")
    elif cfg_dict is not None:
        cfg = munchify(cfg_dict)
        return cfg
    else:
        print(f"At least one argument of cfg_file or cfg_dict should be not None.")