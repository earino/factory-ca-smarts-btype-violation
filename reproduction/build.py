import pathlib
from pathlib import Path

import pandas as pd

from source_io import fetch

INSPECTIONS_URL = 'https://publish.data.ca.gov/dataset/dd553361-ddc6-4fe6-a95f-c9bf3342e0d1/resource/33047e47-7d44-46aa-9e0f-1a0f1b0cad66/download/inspections_2026-11-30.csv'
VIOLATIONS_URL = 'https://publish.data.ca.gov/dataset/dd553361-ddc6-4fe6-a95f-c9bf3342e0d1/resource/9b69a654-0c9a-4865-8d10-38c55b1b8c58/download/violations_2026-11-30.csv'

TARGET = 'violation'
ID_COL = 'row_id'
TIME_COL = 'inspection_date'
FEATURES = ['permit_type', 'regional_board', 'place_county', 'place_city', 'place_zip', 'place_total_size', 'place_total_size_unit', 'inspector_type', 'inspection_month']
INSPECTION_COLUMNS = ['WDID', 'INSPECTION_ID', 'INSPECTION_PURPOSE', 'INSPECTION_DATE', 'PERMIT_TYPE', 'REGIONAL_BOARD', 'PLACE_COUNTY', 'PLACE_CITY', 'PLACE_ZIP', 'PLACE_TOTAL_SIZE', 'PLACE_TOTAL_SIZE_UNIT', 'INSPECTOR_TYPE']
VIOLATION_COLUMNS = ['VIOLATION_SOURCE', 'VIOLATION_SOURCE_ID']
START_DATE = pd.Timestamp('1992-01-01')
END_DATE = pd.Timestamp('2026-11-30')
TRAIN_END = pd.Timestamp('2015-01-01')
EVAL_END = pd.Timestamp('2021-01-01')
_MISSING_TOKENS = {'', 'NA', 'N/A', 'NAN', 'NULL', 'NONE'}

def _as_path(value):
    if isinstance(value, (tuple, list)):
        value = value[0]
    return Path(value)

def _field_error(kind, path, observed, missing, detail=None):
    parts = [f'{kind} field check failed', f'selected archive member {Path(path).name}', f'observed headers {observed!r}', f'missing names {missing!r}']
    if detail:
        parts.append(str(detail))
    return '; '.join(parts)[:4000]

def _read_header(path):
    return list(pd.read_csv(path, nrows=0, dtype=str, encoding='utf-8-sig').columns)

def _read_table(path, columns):
    return pd.read_csv(path, usecols=columns, dtype=str, keep_default_na=False, encoding='utf-8-sig', low_memory=False)

def _text(series):
    return series.fillna('').astype(str).str.strip()

def _missing(series):
    return _text(series).str.upper().isin(_MISSING_TOKENS)

def _feature_text(series):
    out = _text(series)
    return out.mask(_missing(out), '')

def _normalise_id(series):
    out = _text(series)
    out = out.mask(_missing(out), '')
    decimal_zero = out.str.endswith('.0')
    out = out.mask(decimal_zero, out.str.slice(0, -2))
    return out.mask(out.eq(''), pd.NA)

def _check(name, observed, expected, passed):
    return {'check': str(name)[:300], 'observed': str(observed)[:1200], 'expected': str(expected)[:800], 'passed': bool(passed)}

def build(output: pathlib.Path, cache: pathlib.Path):
    output = Path(output)
    cache = Path(cache)
    (output / 'public').mkdir(parents=True, exist_ok=True)
    (output / 'private').mkdir(parents=True, exist_ok=True)

    insp_path = _as_path(fetch(INSPECTIONS_URL, cache, 'inspections_2026-11-30.csv'))
    viol_path = _as_path(fetch(VIOLATIONS_URL, cache, 'violations_2026-11-30.csv'))
    insp_size = insp_path.stat().st_size if insp_path.exists() else 0
    viol_size = viol_path.stat().st_size if viol_path.exists() else 0
    checks = []
    checks.append(_check('source downloads are present', f'{insp_path.name} {insp_size} bytes; {viol_path.name} {viol_size} bytes', 'both local files nonzero', insp_size > 0 and viol_size > 0))
    if insp_size <= 0:
        raise AssertionError(f'empty or missing inspections download; selected archive member {insp_path.name}; size {insp_size}'[:4000])
    if viol_size <= 0:
        raise AssertionError(f'empty or missing violations download; selected archive member {viol_path.name}; size {viol_size}'[:4000])

    insp_header = _read_header(insp_path)
    missing_insp = [name for name in INSPECTION_COLUMNS if name not in insp_header]
    checks.append(_check('inspections required field names are present', f'{len(insp_header)} columns; missing {missing_insp}', f'required names {INSPECTION_COLUMNS}', not missing_insp))
    if missing_insp:
        raise AssertionError(_field_error('inspections', insp_path, insp_header, missing_insp))

    viol_header = _read_header(viol_path)
    missing_viol = [name for name in VIOLATION_COLUMNS if name not in viol_header]
    checks.append(_check('violations required field names are present', f'{len(viol_header)} columns; missing {missing_viol}', f'required names {VIOLATION_COLUMNS}', not missing_viol))
    if missing_viol:
        raise AssertionError(_field_error('violations', viol_path, viol_header, missing_viol))

    insp = _read_table(insp_path, INSPECTION_COLUMNS)
    viol = _read_table(viol_path, VIOLATION_COLUMNS)

    wdid_text = _text(insp['WDID'])
    inspection_id_text = _text(insp['INSPECTION_ID'])
    purpose_text = _text(insp['INSPECTION_PURPOSE'])
    permit_text = _text(insp['PERMIT_TYPE'])
    insp_date = pd.to_datetime(_text(insp['INSPECTION_DATE']), errors='coerce').dt.normalize()
    in_range = insp_date.notna() & insp_date.ge(START_DATE) & insp_date.le(END_DATE)
    b_type = purpose_text.str.lower().eq('b type compliance')
    permit_key = permit_text.str.lower()
    permit_ok = permit_key.isin(['construction', 'industrial'])
    eligible = in_range & (~_missing(wdid_text)) & b_type & permit_ok
    parsed_dates = int(insp_date.notna().sum())
    in_range_count = int(in_range.sum())
    b_type_count = int((in_range & b_type).sum())
    permit_excluded_count = int((in_range & b_type & ~permit_ok).sum())
    eligible_count = int(eligible.sum())
    checks.append(_check('inspection dates parse and fall in range', f'parsed {parsed_dates}; in range {in_range_count}', 'at least one date from 1992-01-01 through 2026-11-30', in_range_count > 0))
    checks.append(_check('B Type compliance inspections are present', f'{b_type_count} B Type rows in range', 'at least one', b_type_count > 0))
    checks.append(_check('Construction or Industrial B Type inspections are present', f'eligible {eligible_count}; excluded other permit types {permit_excluded_count}', 'positive eligible population', eligible_count > 0))
    if eligible_count == 0:
        raise AssertionError(f'no eligible Construction or Industrial B Type inspections in range; observed headers {insp_header!r}; selected archive member {insp_path.name}'[:4000])

    candidates = insp.loc[eligible].copy()
    candidates['_wdid'] = wdid_text.loc[eligible]
    candidates['_date'] = insp_date.loc[eligible]
    candidates['_id_norm'] = _normalise_id(inspection_id_text.loc[eligible])
    candidates['_id_sort'] = pd.to_numeric(candidates['_id_norm'], errors='coerce')
    candidates = candidates.sort_values(['_wdid', '_date', '_id_sort', '_id_norm'], ascending=[True, True, True, True], na_position='last', kind='mergesort')
    selected = candidates.drop_duplicates(subset=['_wdid'], keep='first').reset_index(drop=True)
    duplicate_selected = int(selected['_wdid'].duplicated().sum())
    checks.append(_check('one selected inspection per WDID', f'duplicate selected WDID rows {duplicate_selected}', '0 duplicates', duplicate_selected == 0))

    missing_selected_id = selected['_id_norm'].isna()
    missing_selected_count = int(missing_selected_id.sum())
    checks.append(_check('selected inspections have usable INSPECTION_ID join keys', f'missing selected join keys {missing_selected_count}', '0 missing', missing_selected_count == 0))
    if missing_selected_count:
        examples = selected.loc[missing_selected_id, ['_wdid', 'INSPECTION_DATE']].head(10).to_dict('records')
        missing_names = ['INSPECTION_ID']
        msg = f'selected inspections lack usable INSPECTION_ID; missing names {missing_names!r}; count {missing_selected_count}; examples {examples!r}; observed headers {insp_header!r}; selected archive member {insp_path.name}'
        raise AssertionError(msg[:4000])

    viol_source_text = _text(viol['VIOLATION_SOURCE'])
    viol_id_text = _text(viol['VIOLATION_SOURCE_ID'])
    viol_id_norm = _normalise_id(viol_id_text)
    inspection_source = viol_source_text.str.lower().eq('inspection')
    inspection_source_count = int(inspection_source.sum())
    checks.append(_check('Inspection-sourced violation rows are present', f'{inspection_source_count} rows', 'at least one', inspection_source_count > 0))
    if inspection_source_count == 0:
        raise AssertionError(_field_error('violations linkage', viol_path, viol_header, ['VIOLATION_SOURCE'], 'no Inspection-sourced rows')[:4000])

    unlinked_source = inspection_source & viol_id_norm.isna()
    unlinked_count = int(unlinked_source.sum())
    usable_source_count = int(inspection_source_count - unlinked_count)
    unlinked_values = sorted(viol_id_text.loc[unlinked_source].drop_duplicates().head(10).tolist())
    checks.append(_check('Inspection-sourced violation source IDs have usable coverage', f'usable {usable_source_count}; unusable {unlinked_count}; observed unusable source-ID values {unlinked_values}', 'at least one usable Inspection-sourced source ID; unusable source IDs cannot match any INSPECTION_ID and do not create positives', usable_source_count > 0))
    if usable_source_count == 0:
        missing_names = ['VIOLATION_SOURCE_ID']
        msg = f'no usable Inspection-sourced violation IDs; missing names {missing_names!r}; unusable count {unlinked_count}; observed unusable values {unlinked_values!r}; observed headers {viol_header!r}; selected archive member {viol_path.name}'
        raise AssertionError(msg[:4000])

    positive_ids = set(viol_id_norm[inspection_source].dropna().astype(str))
    positive_ids.discard('')
    checks.append(_check('Inspection-sourced violation IDs are usable', f'{len(positive_ids)} distinct IDs', 'at least one', len(positive_ids) > 0))
    if not positive_ids:
        missing_names = ['VIOLATION_SOURCE_ID']
        msg = f'no usable Inspection-sourced violation IDs; missing names {missing_names!r}; observed headers {viol_header!r}; selected archive member {viol_path.name}'
        raise AssertionError(msg[:4000])

    selected_ids = set(selected['_id_norm'].dropna().astype(str))
    unknown_source = _missing(viol_source_text) & viol_id_norm.isin(selected_ids)
    unknown_source_count = int(unknown_source.sum())
    checks.append(_check('No missing violation source shadows selected inspections', f'matching rows with missing source {unknown_source_count}', '0', unknown_source_count == 0))
    if unknown_source_count:
        examples = viol.loc[unknown_source, ['VIOLATION_SOURCE', 'VIOLATION_SOURCE_ID']].head(10).to_dict('records')
        msg = f'violations with missing VIOLATION_SOURCE match selected inspections; count {unknown_source_count}; examples {examples!r}; observed headers {viol_header!r}; selected archive member {viol_path.name}'
        raise AssertionError(msg[:4000])

    selected['_target'] = selected['_id_norm'].isin(positive_ids).astype('int64')
    positive_total = int(selected['_target'].sum())
    checks.append(_check('target has positive events', f'{positive_total} positive selected inspections', 'positive count > 0', positive_total > 0))

    out = pd.DataFrame(index=selected.index)
    out[ID_COL] = selected['_wdid'].astype(str)
    out[TIME_COL] = selected['_date'].dt.strftime('%Y-%m-%d')
    out['permit_type'] = _text(selected['PERMIT_TYPE']).str.lower().map({'construction': 'Construction', 'industrial': 'Industrial'})
    out['regional_board'] = _feature_text(selected['REGIONAL_BOARD'])
    out['place_county'] = _feature_text(selected['PLACE_COUNTY'])
    out['place_city'] = _feature_text(selected['PLACE_CITY'])
    out['place_zip'] = _feature_text(selected['PLACE_ZIP'])
    size_raw = _text(selected['PLACE_TOTAL_SIZE'])
    size_missing = _missing(size_raw)
    size_clean = size_raw.mask(size_missing, '').str.replace(',', '', regex=False)
    size_num = pd.to_numeric(size_clean, errors='coerce')
    invalid_size = (~size_missing) & size_num.isna()
    invalid_size_count = int(invalid_size.sum())
    checks.append(_check('PLACE_TOTAL_SIZE is numeric or missing among selected rows', f'invalid non-missing values {invalid_size_count}', '0 invalid non-missing values', invalid_size_count == 0))
    if invalid_size_count:
        examples = selected.loc[invalid_size, ['_wdid', 'INSPECTION_DATE', 'PLACE_TOTAL_SIZE']].head(10).to_dict('records')
        missing_names = ['PLACE_TOTAL_SIZE']
        msg = f'PLACE_TOTAL_SIZE has nonnumeric values among selected rows; missing names {missing_names!r}; count {invalid_size_count}; examples {examples!r}; observed headers {insp_header!r}; selected archive member {insp_path.name}'
        raise AssertionError(msg[:4000])
    out['place_total_size'] = size_num
    out['place_total_size_unit'] = _feature_text(selected['PLACE_TOTAL_SIZE_UNIT'])
    out['inspector_type'] = _feature_text(selected['INSPECTOR_TYPE'])
    out['inspection_month'] = selected['_date'].dt.month.astype('Int64')
    out[TARGET] = selected['_target'].astype('int64')

    feature_missing = {}
    for col in FEATURES:
        series = out[col]
        if col == 'place_total_size':
            missing_count = int(series.isna().sum())
        else:
            missing_count = int(series.isna().sum() + series.astype(str).str.strip().eq('').sum())
        feature_missing[col] = missing_count
    empty_features = [col for col in FEATURES if feature_missing[col] >= len(out)]
    checks.append(_check('declared features have non-missing coverage', f'missing counts {feature_missing}', 'each declared feature has at least one non-missing value', not empty_features))
    if empty_features:
        msg = f'declared feature coverage is empty; missing names {empty_features!r}; missing counts {feature_missing!r}; observed headers {insp_header!r}; selected archive member {insp_path.name}'
        raise AssertionError(msg[:4000])

    dates = selected['_date']
    train_mask = dates.lt(TRAIN_END)
    eval_mask = dates.ge(TRAIN_END) & dates.lt(EVAL_END)
    holdout_mask = dates.ge(EVAL_END) & dates.le(END_DATE)
    covered = train_mask | eval_mask | holdout_mask
    checks.append(_check('all selected rows fall into one fixed split', f'uncovered rows {int((~covered).sum())}', '0 uncovered', bool(covered.all())))
    sort_cols = [TIME_COL, ID_COL]
    train = out.loc[train_mask].sort_values(sort_cols, kind='mergesort').reset_index(drop=True)
    evaluation = out.loc[eval_mask].sort_values(sort_cols, kind='mergesort').reset_index(drop=True)
    holdout = out.loc[holdout_mask].sort_values(sort_cols, kind='mergesort').reset_index(drop=True)
    split_counts = {'train': int(len(train)), 'eval': int(len(evaluation)), 'holdout': int(len(holdout))}
    split_positives = {'train': int(train[TARGET].sum()), 'eval': int(evaluation[TARGET].sum()), 'holdout': int(holdout[TARGET].sum())}
    checks.append(_check('fixed chronological splits are nonempty', f'{split_counts}', 'each split nonempty', all(count > 0 for count in split_counts.values())))
    checks.append(_check('each split contains positive events', f'{split_positives}', 'each split positive count > 0', all(count > 0 for count in split_positives.values())))

    expected_columns = [ID_COL, TIME_COL] + FEATURES + [TARGET]
    schema_ok = all(list(frame.columns) == expected_columns for frame in [train, evaluation, holdout])
    checks.append(_check('output columns match declared schema', f'train {list(train.columns)}; eval {list(evaluation.columns)}; holdout {list(holdout.columns)}', f'expected {expected_columns}', schema_ok))
    if not schema_ok:
        raise AssertionError(f'output schema mismatch; train {list(train.columns)!r}; eval {list(evaluation.columns)!r}; holdout {list(holdout.columns)!r}; expected {expected_columns!r}'[:4000])

    duplicate_ids = int(out[ID_COL].duplicated().sum())
    checks.append(_check('shipped IDs are unique', f'duplicate IDs {duplicate_ids}', '0 duplicates', duplicate_ids == 0))
    target_values = sorted(out[TARGET].dropna().unique().tolist())
    checks.append(_check('target is binary', f'values {target_values}', '0 and 1 only', set(target_values).issubset({0, 1})))

    failed = [c for c in checks if not c['passed']]
    if failed:
        parts = []
        for c in failed:
            parts.append('{}; observed {}; expected {}'.format(c['check'], c['observed'], c['expected']))
        raise AssertionError('; '.join(parts)[:4000])

    train.to_csv(output / 'public' / 'train.csv', index=False)
    evaluation.to_csv(output / 'public' / 'eval.csv', index=False)
    holdout.to_csv(output / 'private' / 'holdout.csv', index=False)
    return checks
