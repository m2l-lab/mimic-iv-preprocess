"""Complete the ICD-10 code lists of the 25 benchmark phenotypes with the HCUP CCS for ICD-10-CM (beta, v2019.1).

Sources (resources/): ccs_icd9cm_dx.csv (CCS 2015, ICD-9-CM) and ccs_beta_icd10cm_dx.csv (beta CCS v2019.1,
ICD-10-CM), extracted from the HCUP files via https://github.com/vcastro/CCS.
"""

import argparse
import os
from collections import Counter

import pandas as pd
import yaml

RESOURCES = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'resources')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--input', default=os.path.join(RESOURCES, 'icd_9_10_definitions_versioned.yaml'))
    parser.add_argument('--output', default=os.path.join(RESOURCES, 'icd_9_10_definitions_ccs.yaml'))
    args = parser.parse_args()

    defs = yaml.safe_load(open(args.input))
    ccs9 = pd.read_csv(os.path.join(RESOURCES, 'ccs_icd9cm_dx.csv'), dtype=str)
    ccs10 = pd.read_csv(os.path.join(RESOURCES, 'ccs_beta_icd10cm_dx.csv'), dtype=str)
    cat9 = dict(zip(ccs9.icd9_code, ccs9.ccs_category))
    cat10 = dict(zip(ccs10.icd10_code, ccs10.ccs_category))
    codes_by_cat = ccs10.groupby('ccs_category').icd10_code.apply(set)

    moved = set()
    for group, d in defs.items():
        if not d['use_in_benchmark']:
            continue
        cats = Counter(cat9.get(c) for c in d['icd9_codes'])
        if len(cats) != 1 or None in cats:
            raise ValueError('{}: ICD-9 codes do not map to a single CCS category ({})'.format(group, dict(cats)))
        cat = next(iter(cats))
        old = set(d['icd10_codes'])
        new = codes_by_cat[cat] | {c for c in old if c not in cat10}
        print('{:60.60s} CCS {:>3}: ICD-10 {:4d} -> {:4d} (removed {:2d})'.format(
            group, cat, len(old), len(new), len(old - new)))
        d['icd10_codes'] = sorted(new)
        d['ccs_category'] = int(cat)
        moved |= new

    for group, d in defs.items():
        if not d['use_in_benchmark']:
            d['icd10_codes'] = [c for c in d['icd10_codes'] if c not in moved]

    with open(args.output, 'w') as f:
        yaml.safe_dump(defs, f, sort_keys=False)
    print('-> {}'.format(args.output))


if __name__ == '__main__':
    main()
