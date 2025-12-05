from django.shortcuts import render
from django.conf import settings
from django.http import JsonResponse, HttpResponseBadRequest
from django.views.decorators.http import require_POST
from django.views.decorators.csrf import csrf_exempt
from django.middleware.csrf import get_token

import json
import os

from typing import Dict, Any, Optional, List
from datetime import datetime, date
from statistics import mean
from collections import Counter


def load_dataset() -> Optional[Dict[str, Any]]:
    file_path = os.path.join(settings.BASE_DIR, 'dataset.json')

    try:
        with open(file_path, 'r', encoding='utf-8') as f:
            pharma_data = json.load(f)
        return pharma_data
    except FileNotFoundError:
        return None
    except json.JSONDecodeError:
        return None
    except Exception:
        return None


def _safe_lower(s):
    return s.strip().lower() if isinstance(s, str) else s


def _load_dataset():
    DATASET_PATH = os.path.join(settings.BASE_DIR, "dataset.json")
    if not os.path.exists(DATASET_PATH):
        raise FileNotFoundError(f"dataset.json not found at {DATASET_PATH}")
    with open(DATASET_PATH, "r", encoding="utf-8") as f:
        return json.load(f)


def _parse_date(d):
    # Accept YYYY-MM-DD strings; return date object or None
    if not d:
        return None
    try:
        return datetime.fromisoformat(d).date()
    except Exception:
        # try common formats
        for fmt in ("%Y-%m-%d", "%d-%m-%Y", "%Y/%m/%d"):
            try:
                return datetime.strptime(d, fmt).date()
            except Exception:
                pass
    return None


def _first_last_dates(dates: List[date]):
    dates = [d for d in dates if d is not None]
    if not dates:
        return None, None
    return min(dates), max(dates)


def _rank_numeric_map(values_map: Dict[str, float]):
    # returns dict with min, max, and ranking order
    items = [(k, v) for k, v in values_map.items() if v is not None]
    if not items:
        return {"min": None, "max": None, "ranks": {}}
    sorted_items = sorted(items, key=lambda kv: kv[1])
    ranks = {k: i + 1 for i, (k, _) in enumerate(sorted_items)}  # 1 = lowest
    return {
        "min": sorted_items[0],
        "max": sorted_items[-1],
        "ranks": ranks,
    }


@require_POST
@csrf_exempt  # Changed from @csrf_protect to @csrf_exempt
def compare_molecules_view(request):
    """
    POST body: { "molecules": ["pirfenidone", "metformin", ...] }

    Response: JSON with per-molecule metrics and comparisons/differences
    """
    try:
        payload = json.loads(request.body.decode("utf-8"))
    except Exception:
        return HttpResponseBadRequest("Invalid JSON")

    molecules = payload.get("molecules")
    if not isinstance(molecules, list) or not molecules:
        return HttpResponseBadRequest("Please provide a non-empty 'molecules' list in request body.")

    dataset = {}
    try:
        dataset = _load_dataset()
    except FileNotFoundError as e:
        return JsonResponse({"error": str(e)}, status=500)
    except Exception as e:
        return JsonResponse({"error": f"Failed to load dataset.json: {e}"}, status=500)

    # Normalize lookup keys to lower-case (dataset keys appear lower-case in file)
    patent_data = dataset.get("patent_landscape", {}) or dataset.get("patent_analysis", {})
    clinical_data = dataset.get("clinical_trials", {}) or {}
    market_data = dataset.get("exim_trade_data", {}) or {}

    # Prepare results
    per_molecule: Dict[str, Dict[str, Any]] = {}
    # Helper accumulators for comparisons
    comparison_numeric_accumulators = {
        "active_us_patents_count": {},
        "total_trials": {},
        "completed_trials": {},
        "failed_trials": {},
        "api_export_volume_tons": {},
        "api_export_value_usd_millions": {},
        "formulation_import_value_usd_millions": {},
        "avg_enrollment_active_trials": {},
    }

    for raw_name in molecules:
        name_key = _safe_lower(raw_name)
        if not name_key:
            continue

        entry = {}
        # PATENT & IP METRICS
        p = patent_data.get(name_key) or patent_data.get(raw_name.lower()) or {}
        # The dataset has nested keys and slightly different schemas across sections; be defensive.
        base_patent_status = p.get("base_molecule_patent_status") or p.get("base_molecule_patent_status", None) or p.get("fto_status") or p.get("freedom_to_operate")
        active_patents = p.get("active_patents_us") or p.get("active_patents") or p.get("active_patents_us", []) or p.get("active_patents_us", []) or p.get("active_patents_us", [])
        # active_patents should be list of dicts
        if not isinstance(active_patents, list):
            active_patents = []

        # Active US patents count
        active_us_patents_count = len(active_patents)
        # Patent expiry dates (from active patents)
        expiry_dates = []
        patent_types_counter = Counter()
        orange_book_count = 0
        litigation_counts = Counter()
        for ap in active_patents:
            ed = ap.get("expiry_date") or ap.get("expiry") or ap.get("issue_date") or ap.get("expiry_date")
            if ed:
                parsed = _parse_date(ed)
                if parsed:
                    expiry_dates.append(parsed)
            ptype = ap.get("patent_type") or ap.get("patent_type")
            if ptype:
                patent_types_counter[_safe_lower(ptype)] += 1
            # orange book field is sometimes boolean
            if ap.get("orange_book_listed") in (True, "true", "True"):
                orange_book_count += 1
            lit_status = ap.get("litigation_status") or ap.get("litigation_status")
            if lit_status:
                litigation_counts[_safe_lower(lit_status)] += 1

        earliest_expiry, latest_expiry = _first_last_dates(expiry_dates)

        # patent thicket complexity: use total_active_family_count if present, else count of active patents
        patent_thicket_complexity = p.get("total_active_family_count") or p.get("total_active_family_count", None) or active_us_patents_count

        entry["patent"] = {
            "base_molecule_patent_status": base_patent_status,
            "active_us_patents_count": active_us_patents_count,
            "earliest_active_patent_expiry": earliest_expiry.isoformat() if earliest_expiry else None,
            "latest_active_patent_expiry": latest_expiry.isoformat() if latest_expiry else None,
            "patent_types_breakdown": dict(patent_types_counter),
            "freedom_to_operate": p.get("freedom_to_operate") or p.get("fto_status"),
            "orange_book_listings_count": orange_book_count,
            "litigation_status_counts": dict(litigation_counts),
            "patent_thicket_complexity": patent_thicket_complexity,
        }

        # CLINICAL DEVELOPMENT METRICS
        c = clinical_data.get(name_key) or clinical_data.get(raw_name.lower()) or {}
        total_trials = c.get("total_trials") or 0
        active_trials = c.get("active_trials") or []
        completed_trials = c.get("completed_trials") or 0
        failed_trials = c.get("failed_trials") or 0
        approved_indications = c.get("approved_indications") or []
        indication_distribution = c.get("indication_distribution") or {}
        # active trials by phase counts
        phases = Counter()
        status_dist = Counter()
        enrollments = []
        estimated_completion_dates = []
        for at in active_trials:
            ph = at.get("phase")
            if ph:
                phases[_safe_lower(ph)] += 1
            st = at.get("status")
            if st:
                status_dist[_safe_lower(st)] += 1
            en = at.get("enrollment")
            if isinstance(en, (int, float)):
                enrollments.append(en)
            # estimated completion
            est = at.get("estimated_completion")
            if est:
                parsed = _parse_date(est)
                if parsed:
                    estimated_completion_dates.append(parsed)

        avg_enrollment_active = float(mean(enrollments)) if enrollments else None
        nearest_completion = None
        if estimated_completion_dates:
            nearest_completion = min(estimated_completion_dates).isoformat()

        entry["clinical"] = {
            "total_clinical_trials": total_trials,
            "active_trials_count_by_phase": dict(phases),
            "completed_trials_count": completed_trials,
            "failed_trials_count": failed_trials,
            "approved_indications_count": len(approved_indications),
            "pipeline_diversity_indications_count": len(indication_distribution.keys()) if isinstance(indication_distribution, dict) else None,
            "current_trial_status_distribution": dict(status_dist),
            "average_enrollment_size_active_trials": avg_enrollment_active,
            "nearest_estimated_completion_date": nearest_completion,
            "sponsor_type_breakdown": c.get("sponsor_breakdown") or c.get("sponsor_breakdown", {}),
        }

        # MARKET & COMMERCIAL METRICS
        m = market_data.get(name_key) or market_data.get(raw_name.lower()) or {}
        api_exports = m.get("api_exports_2023") or {}
        # sum volumes & values across listed countries (if present)
        total_api_volume = 0.0
        total_api_value = 0.0
        price_per_kg_regions = {}
        market_shares = {}
        yoy_list = []
        top_destinations = {}
        for region, stats in (api_exports.items() if isinstance(api_exports, dict) else []):
            vol = stats.get("volume_metric_tons") or 0
            val = stats.get("value_usd_millions") or 0
            avg_price = stats.get("avg_price_per_kg") or None
            market_share = stats.get("market_share_percent") or None
            yoy = stats.get("yoy_growth")
            total_api_volume += vol
            total_api_value += val
            if avg_price:
                price_per_kg_regions[region] = avg_price
            if market_share is not None:
                market_shares[region] = market_share
            if isinstance(yoy, (int, float)):
                yoy_list.append(yoy)
            if stats.get("top_destinations"):
                top_destinations[region] = stats.get("top_destinations")

        # formulation imports
        formulation_imports = m.get("formulation_imports_2023") or {}
        total_formulation_import_value = 0.0
        import_dependency = {}
        for region, stats in (formulation_imports.items() if isinstance(formulation_imports, dict) else []):
            val = stats.get("value_usd_millions") or 0
            total_formulation_import_value += val
            if stats.get("import_dependency_percent") is not None:
                import_dependency[region] = stats.get("import_dependency_percent")

        entry["market"] = {
            # dataset may not include global therapy area market size; return None when missing
            "global_therapy_area_market_size_usd": m.get("global_therapy_area_market_size_usd"),
            "api_export_volume_metric_tons_total": total_api_volume,
            "api_export_value_usd_millions_total": total_api_value,
            "avg_price_per_kg_by_region": price_per_kg_regions,
            "formulation_import_value_usd_millions_total": total_formulation_import_value,
            "market_share_percent_by_region": market_shares,
            "yoy_growth_average_percent": float(mean(yoy_list)) if yoy_list else None,
            "import_dependency_percent_by_region": import_dependency,
            "top_destinations_by_api_region": top_destinations,
        }

        per_molecule[name_key] = entry

        # accumulate numeric values for comparisons
        comparison_numeric_accumulators["active_us_patents_count"][name_key] = active_us_patents_count
        comparison_numeric_accumulators["total_trials"][name_key] = total_trials
        comparison_numeric_accumulators["completed_trials"][name_key] = completed_trials
        comparison_numeric_accumulators["failed_trials"][name_key] = failed_trials
        comparison_numeric_accumulators["api_export_volume_tons"][name_key] = total_api_volume
        comparison_numeric_accumulators["api_export_value_usd_millions"][name_key] = total_api_value
        comparison_numeric_accumulators["formulation_import_value_usd_millions"][name_key] = total_formulation_import_value
        comparison_numeric_accumulators["avg_enrollment_active_trials"][name_key] = avg_enrollment_active

    # Build simple comparisons/differences across molecules:
    comparisons = {}
    for metric_key, map_values in comparison_numeric_accumulators.items():
        comparisons[metric_key] = _rank_numeric_map(map_values)

    response = {
        "source": "dataset.json",
        "note": "CSRF protection is disabled for this endpoint to allow easier API access.",
        "molecules_requested": molecules,
        "molecules_data": per_molecule,
        "comparisons": comparisons,
    }

    return JsonResponse(response, json_dumps_params={"indent": 2}, safe=False)


def get_csrf_token(request):
    """
    Simple view to get CSRF token for the frontend
    """
    token = get_token(request)
    return JsonResponse({'csrfToken': token})


def iqvia_api(request):
    area_query = request.GET.get('area')
    
    if not area_query:
        return JsonResponse({
            "error": "Missing 'area' query parameter.",
            "usage_example": "/api/iqvia?area=respiratory"
        }, status=400)
        
    area_key = area_query.lower()

    pharma_data = load_dataset()

    if pharma_data is None:
        return JsonResponse({"error": "Data file not found or could not be loaded on server."}, status=500)

    try:
        therapy_areas_data = pharma_data['market_intelligence_iqvia']['therapy_areas']
        
        if area_key not in therapy_areas_data:
            available_areas = list(therapy_areas_data.keys())
            return JsonResponse({
                "error": f"Therapy area '{area_query}' not found.",
                "available_areas": available_areas
            }, status=404)
            
        area_data = therapy_areas_data[area_key]

    except KeyError as e:
        return JsonResponse({"error": f"Data structure mismatch. Missing expected key: {e}"}, status=500)

    try:
        market_size = area_data.get('global_market_size_usd_millions')
        cagr = area_data.get('cagr_forecasted')
        forecast_period = area_data.get('forecast_period')
        
        disease_data = area_data.get('top_diseases', [])
        
        competitor_data = []
        for disease in disease_data:
            disease_market_size = disease.get('market_data', {}).get('market_size_usd_millions')
            players_raw = disease.get('market_data', {}).get('key_players_market_share', [])
            players = [
                {
                    "company": player.get('company'),
                    "market_share_percent": player.get('share_percent')
                }
                for player in players_raw
            ]
            
            competitor_data.append({
                "disease_name": disease.get('disease_name'),
                "disease_market_size_usd_millions": disease_market_size,
                "key_players": players
            })

        response_data = {
            "therapy_area": area_data.get('therapy_area_name', area_key),
            "global_market_size_usd_millions": market_size,
            "cagr_forecasted_percent": cagr,
            "forecast_period": forecast_period,
            "disease_markets_and_competitors": competitor_data
        }
        
        return JsonResponse(response_data, status=200, json_dumps_params={'indent': 2})

    except Exception as e:
        return JsonResponse({"error": f"An error occurred while processing data for '{area_key}': {str(e)}"}, status=500)


def clinical_trials_api(request):
    molecule_query = request.GET.get('molecule')

    if not molecule_query:
        return JsonResponse({
            "error": "Missing 'molecule' query parameter.",
            "usage_example": "/api/trials?molecule=pirfenidone"
        }, status=400)

    molecule_key = molecule_query.lower()
    
    pharma_data = load_dataset()

    if pharma_data is None:
        return JsonResponse({"error": "Data file not found or could not be loaded on server."}, status=500)

    try:
        trials_data = pharma_data['clinical_trials']
        
        if molecule_key not in trials_data:
            available_molecules = list(trials_data.keys())
            return JsonResponse({
                "error": f"Molecule '{molecule_query}' not found.",
                "available_molecules": available_molecules
            }, status=404)
            
        molecule_data = trials_data[molecule_key]

    except KeyError as e:
        return JsonResponse({"error": f"Data structure mismatch. Missing expected key: {e}"}, status=500)

    try:
        active_trials_raw = molecule_data.get('active_trials', [])
        
        ongoing_trials_and_sponsors = []
        for trial in active_trials_raw:
            ongoing_trials_and_sponsors.append({
                "nct_id": trial.get('nct_id'),
                "title": trial.get('title'),
                "phase": trial.get('phase'),
                "status": trial.get('status'),
                "sponsor": trial.get('sponsor'),
                "indication": trial.get('indication'),
                "enrollment": trial.get('enrollment'),
                "estimated_completion": trial.get('estimated_completion')
            })

        response_data = {
            "molecule_name": molecule_data.get('molecule_name'),
            "drug_class": molecule_data.get('drug_class'),
            "total_trials_reported": molecule_data.get('total_trials'),
            "active_trials_count": len(ongoing_trials_and_sponsors),
            "ongoing_trials_and_sponsors": ongoing_trials_and_sponsors,
            "sponsor_breakdown": molecule_data.get('sponsor_breakdown'),
            "indication_distribution": molecule_data.get('indication_distribution')
        }

        return JsonResponse(response_data, status=200, json_dumps_params={'indent': 2})

    except Exception as e:
        return JsonResponse({"error": f"An error occurred while processing data for '{molecule_key}': {str(e)}"}, status=500)

    
def exim_trade_api(request):
    molecule_query = request.GET.get('molecule')

    if not molecule_query:
        return JsonResponse({
            "error": "Missing 'molecule' query parameter.",
            "usage_example": "/api/exim-trade?molecule=metformin"
        }, status=400)

    molecule_key = molecule_query.lower()
    
    pharma_data = load_dataset()

    if pharma_data is None:
        return JsonResponse({"error": "Data file not found or could not be loaded on server."}, status=500)

    try:
        trade_data = pharma_data['exim_trade_data']
        
        if molecule_key not in trade_data:
            available_molecules = list(trade_data.keys())
            return JsonResponse({
                "error": f"Molecule '{molecule_query}' not found in trade data.",
                "available_molecules": available_molecules
            }, status=404)
            
        molecule_data = trade_data[molecule_key]

    except KeyError as e:
        return JsonResponse({"error": f"Data structure mismatch. Missing expected key: {e}"}, status=500)

    try:
        response_data = {
            "molecule_name": molecule_data.get('molecule_name'),
            "api_exports_2023": molecule_data.get('api_exports_2023'),
            "formulation_imports_2023": molecule_data.get('formulation_imports_2023'),
            "market_trend": molecule_data.get('market_trend'),
            "forecast_2024_2026": molecule_data.get('forecast_2024_2026')
        }

        return JsonResponse(response_data, status=200, json_dumps_params={'indent': 2})

    except Exception as e:
        return JsonResponse({"error": f"An error occurred while processing data for '{molecule_key}': {str(e)}"}, status=500)


def patent_landscape_api(request):
    molecule_query = request.GET.get('molecule')

    if not molecule_query:
        return JsonResponse({
            "error": "Missing 'molecule' query parameter.",
            "usage_example": "/api/patents?molecule=semaglutide"
        }, status=400)

    molecule_key = molecule_query.lower()
    
    pharma_data = load_dataset()

    if pharma_data is None:
        return JsonResponse({"error": "Data file not found or could not be loaded on server."}, status=500)

    try:
        patent_data = pharma_data['patent_landscape']
        
        if molecule_key not in patent_data:
            available_molecules = list(patent_data.keys())
            return JsonResponse({
                "error": f"Molecule '{molecule_query}' not found in patent landscape data.",
                "available_molecules": available_molecules
            }, status=404)
            
        molecule_data = patent_data[molecule_key]

    except KeyError as e:
        return JsonResponse({"error": f"Data structure mismatch. Missing expected key: {e}"}, status=500)

    try:
        response_data = {
            "molecule_name": molecule_data.get('molecule_name'),
            "molecule_details": molecule_data.get('molecule_details'),
            "base_molecule_patent_status": molecule_data.get('base_molecule_patent_status'),
            "fto_status": molecule_data.get('freedom_to_operate'),
            "active_patents_us": molecule_data.get('active_patents_us'),
            "key_expired_patents": molecule_data.get('key_expired_patents'),
            "innovation_trends": {
                "white_space_opportunities": molecule_data.get('white_space_opportunities'),
                "recommended_strategy": molecule_data.get('recommended_strategy')
            },
            "patent_counts": {
                "expired_patents_count": molecule_data.get('expired_patents_count')
            }
        }

        return JsonResponse(response_data, status=200, json_dumps_params={'indent': 2})

    except Exception as e:
        return JsonResponse({"error": f"An error occurred while processing data for '{molecule_key}': {str(e)}"}, status=500)


def _flatten_knowledge_base(kb_data: Dict[str, Any]) -> Dict[str, Any]:
    """
    Converts the nested knowledge base into a simple
    {doc_id: doc_data} lookup map.
    """
    doc_map = {}
    for category, sub_categories in kb_data.items():
        for doc_key, doc_data in sub_categories.items():
            if isinstance(doc_data, dict) and 'document_id' in doc_data:
                # Use the document_id as the key for fast lookup
                doc_map[doc_data['document_id']] = doc_data
    return doc_map


def internal_knowledge_base_api(request):
    doc_id_query = request.GET.get('doc_id')

    if not doc_id_query:
        return JsonResponse({
            "error": "Missing 'doc_id' query parameter.",
            "usage_example": "/api/knowledge-base?doc_id=STRAT-2024-001"
        }, status=400)
    
    pharma_data = load_dataset()

    if pharma_data is None:
        return JsonResponse({"error": "Data file not found or could not be loaded on server."}, status=500)

    try:
        kb_data = pharma_data['internal_knowledge_base']
        
        # This is the essential step
        doc_map = _flatten_knowledge_base(kb_data)
        
        if doc_id_query not in doc_map:
            available_docs = list(doc_map.keys())
            return JsonResponse({
                "error": f"Document ID '{doc_id_query}' not found.",
                "available_document_ids": available_docs
            }, status=404)
            
        document_data = doc_map[doc_id_query]
        
        response_data = {
            "document_metadata": document_data,
            "synthetic_pdf_url": f"/media/synthetic_pdfs/{document_data.get('document_id', 'doc')}.pdf"
        }

        return JsonResponse(response_data, status=200, json_dumps_params={'indent': 2})

    except KeyError as e:
        return JsonResponse({"error": f"Data structure mismatch. Missing expected key: {e}"}, status=500)
    except Exception as e:
        return JsonResponse({"error": f"An error occurred while processing data for doc '{doc_id_query}': {str(e)}"}, status=500)


def patent_analysis_api(request):
    molecule_query = request.GET.get('molecule')

    if not molecule_query:
        return JsonResponse({
            "error": "Missing 'molecule' query parameter.",
            "usage_example": "/api/patent-analysis?molecule=metformin"
        }, status=400)

    molecule_key = molecule_query.lower()
    
    pharma_data = load_dataset()

    if pharma_data is None:
        return JsonResponse({"error": "Data file not found or could not be loaded on server."}, status=500)

    try:
        patent_data = pharma_data['patent_analysis']
        
        if molecule_key not in patent_data:
            available_molecules = list(patent_data.keys())
            return JsonResponse({
                "error": f"Molecule '{molecule_query}' not found in patent analysis data.",
                "available_molecules": available_molecules
            }, status=404)
            
        molecule_data = patent_data[molecule_key]

    except KeyError as e:
        return JsonResponse({"error": f"Data structure mismatch. Missing expected key: {e}"}, status=500)

    try:
        response_data = {
            "molecule_name": molecule_data.get('molecule'),
            "molecule_details": molecule_data.get('molecule_details'),
            "fto_status": molecule_data.get('fto_status'),
            "active_patents_us": molecule_data.get('active_patents'),
            "key_expired_patents": molecule_data.get('key_expired_patents'),
            "innovation_trends": {
                "strategic_opportunity_analysis": molecule_data.get('strategic_opportunity_analysis'),
            },
            "patent_counts": {
                "total_active_family_count": molecule_data.get('total_active_family_count'),
                "total_expired_family_count": molecule_data.get('total_expired_family_count')
            }
        }

        return JsonResponse(response_data, status=200, json_dumps_params={'indent': 2})

    except Exception as e:
        return JsonResponse({"error": f"An error occurred while processing data for '{molecule_key}': {str(e)}"}, status=500)