"""Split the combined ICD-9/ICD-10 phenotype definitions into version-specific code lists.
"""

import argparse
import os

import yaml

RESOURCES = os.path.join(os.path.dirname(__file__), '..', 'resources')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--combined', default=os.path.join(RESOURCES, 'icd_9_10_definitions_2.yaml'))
    parser.add_argument('--icd9', default=os.path.join(RESOURCES, 'hcup_ccs_2015_definitions.yaml'))
    parser.add_argument('--output', default=os.path.join(RESOURCES, 'icd_9_10_definitions_versioned.yaml'))
    args = parser.parse_args()

    combined = yaml.safe_load(open(args.combined))
    icd9 = yaml.safe_load(open(args.icd9))

    out, n9, n10 = {}, 0, 0
    for group, d in combined.items():
        original = set(icd9.get(group, {}).get('codes', []))
        missing = original - set(d['codes'])
        if missing:
            raise ValueError('{}: {} ICD-9 codes missing from the combined definitions'.format(group, len(missing)))
        codes9 = sorted({c for c in d['codes'] if c in original})
        codes10 = sorted({c for c in d['codes'] if c not in original})
        n9, n10 = n9 + len(codes9), n10 + len(codes10)
        out[group] = {k: v for k, v in d.items() if k != 'codes'}
        out[group].update({'icd9_codes': codes9, 'icd10_codes': codes10})

    with open(args.output, 'w') as f:
        yaml.safe_dump(out, f, sort_keys=False)
    print('{} groups, {} ICD-9 codes, {} ICD-10 codes -> {}'.format(len(out), n9, n10, args.output))


if __name__ == '__main__':
    main()
