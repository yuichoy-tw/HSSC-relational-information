#!/usr/bin/env python3
"""Extract business keywords and relation triples using a local Ollama model.

Supporting implementation for the HSSC study on incremental predictive value
of corporate governance and LLM-derived business relations.

Input CSV columns (case-sensitive):
    TICKER SYMBOL, COMPANY NAME, BUSINESS DESCRIPT - EXTENDED

Outputs:
    Keywords JSON: ticker -> object containing company_name, topic, keywords.
    Relations JSON: ticker -> list of subject/relation/object dictionaries.
    Failure log: unsuccessful relation responses and retry failures.

The two-stage procedure first extracts keywords, then prompts the model to
select the most reasonable relation for each company-keyword pair. The
original prompts, CLI defaults, parsing and retry behaviour are retained.
The script does not construct annual graphs or train embedding models.
Input descriptions, generated outputs and logs may contain licensed data;
check redistribution rights before sharing them. The caller is responsible
for ensuring descriptions are appropriate for the historical cutoff.

Run with --help for command-line arguments. Requires pandas, requests and
tqdm, and an accessible Ollama generate endpoint with the selected model.
"""

import argparse
import json
import re

import pandas as pd
import requests
from tqdm import tqdm


def call_ollama_model(prompt: str, model: str, api_endpoint: str) -> str:
    """
    Calls the Ollama API with the provided prompt and model.
    
    Args:
        prompt (str): The prompt to send to the LLM.
        model (str): The identifier of the LLM to use.
        api_endpoint (str): The API endpoint URL.
    
    Returns:
        str: The concatenated response from the model or an empty string if an error occurred.
    """
    headers = {"Content-Type": "application/json"}
    data = {
        "model": model,
        "prompt": prompt,
    }

    try:
        response = requests.post(api_endpoint, headers=headers, data=json.dumps(data), stream=True)
        if response.status_code == 200:
            full_response = ""
            # Stream and concatenate response chunks
            for chunk in response.iter_lines():
                if chunk:
                    decoded_chunk = chunk.decode('utf-8')
                    try:
                        chunk_json = json.loads(decoded_chunk)
                        if "response" in chunk_json:
                            full_response += chunk_json["response"]
                    except json.JSONDecodeError:
                        # Skip non-JSON chunks
                        continue
            return full_response
        else:
            print(f"Error: Received status code {response.status_code}")
            print(response.text)
            return ""
    except Exception as e:
        print(f"Exception occurred while calling the model: {e}")
        return ""


def extract_json_from_response(response_text: str, extraction_type: str):
    """
    Extracts a JSON object/array from the given response text based on the extraction type.
    
    Args:
        response_text (str): The raw response text from the LLM.
        extraction_type (str): The type of extraction to perform (e.g., "generate_keywords" or "generate_relations").
    
    Returns:
        The parsed JSON object if extraction is successful; otherwise, None.
    """
    # Preserve the original fallback patterns for historical compatibility.
    regex_patterns = {
        "generate_keywords": r'(\{.*?\})',
        "generate_relations": r'(\[\s*\{.*\}\s*\])',
        "decision_check": r'(\{[\s\S]*?\})'
    }
    try:
        return json.loads(response_text.strip())
    except json.JSONDecodeError:
        json_matches = re.findall(regex_patterns.get(extraction_type, r'(\{.*?\})'), response_text, re.DOTALL)
        for json_str in json_matches:
            try:
                json_data = json.loads(json_str)
                return json_data
            except json.JSONDecodeError:
                continue
    return None


def get_entity_description(df: pd.DataFrame, ticker: str):
    """
    Retrieves the company name and extended business description for the given ticker.
    
    Args:
        df (pd.DataFrame): The DataFrame containing business descriptions.
        ticker (str): The ticker symbol of the company.
    
    Returns:
        tuple: (company_name, description) or (None, None) if data cannot be found.
    """
    try:
        ticker_idx = df.index[df['TICKER SYMBOL'] == ticker].tolist()[0]
        company_name = df.at[ticker_idx, "COMPANY NAME"]
        description = df.at[ticker_idx, "BUSINESS DESCRIPT - EXTENDED"]
        return company_name, description
    except Exception as e:
        print(f"Error retrieving entity description for ticker {ticker}: {e}")
        return None, None


def generate_keywords_prompt(company_name: str, description: str, topic: str, num_keywords: int) -> str:
    """
    Generates a prompt for the LLM to extract keywords from a company's business description.
    
    Args:
        company_name (str): The company name.
        description (str): The extended business description.
        topic (str): The topic (e.g., "Core Business Activities").
        num_keywords (int): The number of keywords to extract.
    
    Returns:
        str: The formatted prompt.
    """
    # Supply placeholders for the expected JSON structure.
    # Historical prompt dates and control tokens are retained verbatim;
    # they do not establish the date of the input information.
    example_keywords = [f"keyword_{i}" for i in range(1, num_keywords + 1)]
    prompt_template = f"""
<|begin_of_text|><|start_header_id|>system<|end_header_id|>
Cutting Knowledge Date: December 2023
Today Date: 23 July 2024
You are an AI assistant specialized in extracting key business information from company descriptions.
When generating the keywords, please follow these naming conventions:
1. Keywords must be in lowercase.
2. Use underscores (_) to separate words.
3. Ensure that all keywords are concise and relevant to the core business activities.
4. company_name is "{company_name}", topic is "{topic}" do not change to lowercase or underscores.
Respond in JSON format.
<|eot_id|>
<|start_header_id|>user<|end_header_id|>
Here is a business description of {company_name}:

"{description}"

Please generate a JSON response with the top {num_keywords} keywords related to the topic "{topic}" in the following format:

{{
  "company_name": "{company_name}",
  "topic": "{topic}",
  "keywords": [
    {", ".join([f'"{kw}"' for kw in example_keywords])}
  ]
}}
<|eot_id|>
"""
    return prompt_template


def process_keywords(df: pd.DataFrame, topic: str, num_keywords: int, model: str, api_endpoint: str) -> dict:
    """
    Processes each ticker from the DataFrame to generate keywords using the LLM.
    
    Args:
        df (pd.DataFrame): The DataFrame containing business descriptions.
        topic (str): The topic for keyword extraction.
        num_keywords (int): The number of keywords to extract per company.
        model (str): The LLM model identifier.
        api_endpoint (str): The API endpoint for the LLM.
    
    Returns:
        dict: A dictionary with tickers as keys and the extracted keyword JSON as values.
    """
    keywords_dict = {}
    tickers = df['TICKER SYMBOL'].tolist()
    failed_tickers = []

    for ticker in tqdm(tickers, desc="Generating Keywords"):
        company_name, description = get_entity_description(df, ticker)
        if company_name is None or description is None:
            print(f"Skipping ticker {ticker} due to missing data.")
            failed_tickers.append(ticker)
            continue

        prompt = generate_keywords_prompt(company_name, description, topic, num_keywords)
        response = call_ollama_model(prompt, model, api_endpoint)
        if response:
            parsed_json = extract_json_from_response(response, "generate_keywords")
            if parsed_json:
                keywords_dict[ticker] = parsed_json
            else:
                print(f"Failed to extract valid JSON for ticker {ticker}.")
                failed_tickers.append(ticker)
        else:
            print(f"No valid response for ticker {ticker}.")
            failed_tickers.append(ticker)

    if failed_tickers:
        print(f"Failed to generate keywords for the following tickers: {failed_tickers}")

    return keywords_dict


def generate_relation_prompt(existing_entity: str, new_entity: str, description: str, num_relations: int) -> str:
    """
    Generates a prompt for the LLM to extract a relation between two entities.
    
    Args:
        existing_entity (str): The first entity (e.g., company name).
        new_entity (str): The second entity (e.g., a keyword).
        description (str): The business description to provide context.
        num_relations (int): The number of relation candidates to generate.
    
    Returns:
        str: The formatted prompt for relation extraction.
    """
    prompt_template = f"""
<|begin_of_text|><|start_header_id|>system<|end_header_id|>
You are an AI assistant specialized in knowledge graph completion.
Your task is to generate valid relations between entities in a knowledge graph. Please strictly follow these syntax, style, and naming guidelines:

1. Use a triple structure for relations: <entity1, relation, entity2>.
2. **Entity Naming Rules**:
   - Use lowercase letters and underscores to separate words (e.g., "ai_research_department", "xyz_corp").
   - Avoid using special characters or numbers unless absolutely necessary.
   - Ensure the entity names are concise, unique, and do not overlap with other entities.
3. **Relation Naming Rules**:
   - Use action words or verbs in lowercase (e.g., "owns", "manages").
   - Ensure each relation is semantically unique and describes a specific relationship between entities.
4. **Description Context**:
   - Use the following description to inform the relationship between the entities:
   - "{description}"
5. **Output Format**:
   - The output must be a valid JSON array of the most reasonable relations.
   - Follow this structure strictly:
[
    {{
    "subject": "[entity1]",
    "relation": "[relation]",
    "object": "[entity2]"
    }},
    ...
]
6. Do not include any explanations or text outside of the JSON. Only output the valid JSON array of relations.

Make sure the output follows these naming conventions and structure strictly.
<|eot_id|>
<|start_header_id|>user<|end_header_id|>
Given the following entities:

1. "{existing_entity}"
2. "{new_entity}"

Step 1: Generate {num_relations} possible relations between these entities, following the knowledge graph syntax and variable naming guidelines, and considering the provided description context.
Step 2: Reflect on which relation is the most reasonable.
Step 3: Output the most reasonable relation **only** in the specified JSON format. Do not include any explanations or text outside the JSON array.
<|eot_id|>
"""
    return prompt_template


def process_relations(df: pd.DataFrame, keywords_dict: dict, num_relations: int,
                      model: str, api_endpoint: str, max_retries: int, failed_log_path: str) -> dict:
    """
    Processes each ticker and its associated keywords to generate relation triples using the LLM.
    
    Args:
        df (pd.DataFrame): The DataFrame containing business descriptions.
        keywords_dict (dict): Dictionary of keywords per ticker.
        num_relations (int): Number of relation candidates to generate.
        model (str): The LLM model identifier.
        api_endpoint (str): The API endpoint for the LLM.
        max_retries (int): Maximum number of retries for failed extractions.
        failed_log_path (str): Path to the log file for recording failed attempts.
    
    Returns:
        dict: A dictionary with tickers as keys and lists of relation triples as values.
    """
    triples = {}
    failed_cases = []
    tickers = df['TICKER SYMBOL'].tolist()

    # Generate relations for each company-keyword pair.
    for ticker in tqdm(tickers, desc="Generating Relations"):
        if ticker not in keywords_dict:
            continue
        for keyword in keywords_dict[ticker].get("keywords", []):
            company_name, description = get_entity_description(df, ticker)
            if company_name is None or description is None:
                continue
            prompt = generate_relation_prompt(company_name, keyword, description, num_relations)
            response = call_ollama_model(prompt, model, api_endpoint)
            if response:
                parsed_json = extract_json_from_response(response, "generate_relations")
                if parsed_json:
                    # Retain the parsed response as returned; no external ranking.
                    if ticker not in triples:
                        triples[ticker] = parsed_json
                    else:
                        triples[ticker] += parsed_json
                else:
                    # Log failure for this (ticker, keyword)
                    with open(failed_log_path, "a") as log_file:
                        log_file.write(f"Failed to extract JSON for ticker {ticker}, keyword {keyword}\n")
                        log_file.write(f"Response:\n{response}\n{'='*50}\n\n")
                    failed_cases.append((ticker, keyword))
            else:
                with open(failed_log_path, "a") as log_file:
                    log_file.write(f"No valid response for ticker {ticker}, keyword {keyword}\n")
                    log_file.write(f"Response:\n{response}\n{'='*50}\n\n")
                failed_cases.append((ticker, keyword))

    # Retry failed relation requests (in addition to the initial attempt).
    for retry in range(max_retries):
        if not failed_cases:
            print("All failed cases have been successfully processed.")
            break
        print(f"Retry {retry+1}/{max_retries} for {len(failed_cases)} failed cases.")
        current_failures = []
        for ticker, keyword in tqdm(failed_cases, desc="Retrying Failed Cases"):
            company_name, description = get_entity_description(df, ticker)
            if company_name is None or description is None:
                continue
            prompt = generate_relation_prompt(company_name, keyword, description, num_relations)
            response = call_ollama_model(prompt, model, api_endpoint)
            if response:
                parsed_json = extract_json_from_response(response, "generate_relations")
                if parsed_json:
                    # Retain the parsed response as returned; no external ranking.
                    if ticker not in triples:
                        triples[ticker] = parsed_json
                    else:
                        triples[ticker] += parsed_json
                else:
                    with open(failed_log_path, "a") as log_file:
                        log_file.write(f"Retry failed: Unable to extract JSON for ticker {ticker}, keyword {keyword}\n")
                        log_file.write(f"Response:\n{response}\n{'='*50}\n\n")
                    current_failures.append((ticker, keyword))
            else:
                with open(failed_log_path, "a") as log_file:
                    log_file.write(f"Retry failed: No valid response for ticker {ticker}, keyword {keyword}\n")
                    log_file.write(f"Response:\n{response}\n{'='*50}\n\n")
                current_failures.append((ticker, keyword))
        failed_cases = current_failures
        if failed_cases:
            print(f"Remaining failed cases: {len(failed_cases)}")
        else:
            print("All failed cases resolved.")

    if failed_cases:
        print(f"Failed to process the following after {max_retries} attempts: {failed_cases}")

    return triples


def main(args):
    """
    Main function to orchestrate the keyword and relation extraction processes.
    
    Args:
        args: Parsed command-line arguments.
    """
    # Load the CSV file containing business descriptions
    df = pd.read_csv(args.input_csv)

    # Stage 1: keyword extraction.
    print("Starting keyword extraction...")
    keywords_dict = process_keywords(df, args.topic, args.num_keywords, args.model, args.api_endpoint)

    # Save the extracted keywords to the specified output file
    with open(args.output_keywords, "w") as f:
        json.dump(keywords_dict, f, indent=2)
    print(f"Keyword extraction completed. Results saved to {args.output_keywords}")

    # Stage 2: relation extraction.
    print("Starting relation extraction...")
    triples = process_relations(df, keywords_dict, args.num_relations,
                                args.model, args.api_endpoint, args.max_retries, args.failed_log)

    # Save the generated relation triples to the specified output file
    with open(args.output_relations, "w") as f:
        json.dump(triples, f, indent=2)
    print(f"Relation extraction completed. Results saved to {args.output_relations}")


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description="LLM-based Keyword and Relation Extraction Tool")
    parser.add_argument("--input_csv", type=str, required=True,
                        help="Path to the input CSV file containing business descriptions.")
    parser.add_argument("--output_keywords", type=str, required=True,
                        help="Path to the output JSON file for extracted keywords.")
    parser.add_argument("--output_relations", type=str, required=True,
                        help="Path to the output JSON file for extracted relation triples.")
    parser.add_argument("--failed_log", type=str, default="failed_generation.log",
                        help="Path to the log file for failed relation extractions.")
    parser.add_argument("--topic", type=str, default="Core Business Activities",
                        help="Topic for keyword extraction.")
    parser.add_argument("--num_keywords", type=int, default=3,
                        help="Number of keywords to extract per company.")
    parser.add_argument("--num_relations", type=int, default=3,
                        help="Number of relation candidates to generate per keyword.")
    parser.add_argument("--max_retries", type=int, default=10,
                        help="Maximum number of retries for failed relation extractions.")
    parser.add_argument("--model", type=str, default="llama3.1",
                        help="Model identifier for the LLM.")
    parser.add_argument("--api_endpoint", type=str, default="http://localhost:11434/api/generate",
                        help="API endpoint for the LLM model.")

    args = parser.parse_args()
    main(args)
