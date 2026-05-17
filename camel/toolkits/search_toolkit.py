# ========= Copyright 2023-2024 @ CAMEL-AI.org. All Rights Reserved. =========
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
# ========= Copyright 2023-2024 @ CAMEL-AI.org. All Rights Reserved. =========
import datetime
import calendar
import os
import warnings
import xml.etree.ElementTree as ET
from typing import Any, Dict, List, Literal, Optional, Tuple, TypeAlias, Union
from urllib.parse import parse_qs, unquote, urlparse

import requests
from loguru import logger
from retry import retry
from urllib3.exceptions import InsecureRequestWarning

from camel.toolkits.base import BaseToolkit
from camel.toolkits.function_tool import FunctionTool
from camel.utils import api_keys_required, dependencies_required
from camel.agents import ChatAgent
from camel.models import ModelFactory
from camel.types import ModelType, ModelPlatformType

REQUEST_TIMEOUT_SECS = 20
DEFAULT_REQUEST_HEADERS = {
    "User-Agent": (
        "Mozilla/5.0 (X11; Linux x86_64) "
        "AppleWebKit/537.36 (KHTML, like Gecko) "
        "Chrome/122.0.0.0 Safari/537.36"
    ),
    "Accept-Language": "en-US,en;q=0.9",
}
TLS_FALLBACK_HOSTS = {
    "wikipedia.org",
    "archive.org",
    "web.archive.org",
}

warnings.filterwarnings("ignore", category=InsecureRequestWarning)


class SearchToolkit(BaseToolkit):
    r"""A class representing a toolkit for web search.

    This class provides methods for searching information on the web using
    search engines like Google, DuckDuckGo, Wikipedia and Wolfram Alpha, Brave.
    """

    @staticmethod
    def _host_matches(url: str, suffixes: set[str]) -> bool:
        try:
            host = (urlparse(url).netloc or "").split(":")[0].lower()
        except Exception:
            return False
        return any(host == suffix or host.endswith(f".{suffix}") for suffix in suffixes)

    @classmethod
    def _request_with_fallback(
        cls,
        method: str,
        url: str,
        *,
        timeout: int = REQUEST_TIMEOUT_SECS,
        headers: Optional[Dict[str, str]] = None,
        allow_insecure_fallback: bool = True,
        **kwargs: Any,
    ) -> requests.Response:
        request_headers = dict(DEFAULT_REQUEST_HEADERS)
        if headers:
            request_headers.update(headers)

        try:
            response = requests.request(
                method,
                url,
                headers=request_headers,
                timeout=timeout,
                **kwargs,
            )
            response.raise_for_status()
            return response
        except requests.RequestException as exc:
            if not allow_insecure_fallback or kwargs.get("verify") is False:
                raise

            should_retry_insecure = isinstance(
                exc,
                (
                    requests.exceptions.SSLError,
                    requests.exceptions.ReadTimeout,
                    requests.exceptions.ConnectionError,
                ),
            )
            if not should_retry_insecure or not cls._host_matches(
                url, TLS_FALLBACK_HOSTS
            ):
                raise

            response = requests.request(
                method,
                url,
                headers=request_headers,
                timeout=timeout,
                verify=False,
                **kwargs,
            )
            response.raise_for_status()
            return response

    def _fetch_wikipedia_page(self, entity: str) -> Optional[Dict[str, str]]:
        base_url = "https://en.wikipedia.org/w/api.php"
        query_params = {
            "action": "query",
            "format": "json",
            "formatversion": 2,
            "redirects": 1,
            "titles": entity,
            "prop": "extracts|info",
            "inprop": "url",
            "explaintext": 1,
            "exsectionformat": "plain",
        }

        response = self._request_with_fallback(
            "GET",
            base_url,
            params=query_params,
        )
        data = response.json()
        pages = data.get("query", {}).get("pages", [])
        if not pages:
            return None

        page = pages[0]
        if page.get("missing"):
            return None

        title = page.get("title") or entity
        url = page.get("fullurl") or (
            f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}"
        )
        content = (page.get("extract") or "").strip()
        return {
            "url": url,
            "title": title,
            "content": content,
        }

    def _search_wikipedia_titles(self, entity: str) -> List[Dict[str, str]]:
        base_url = "https://en.wikipedia.org/w/api.php"
        params = {
            "action": "query",
            "format": "json",
            "list": "search",
            "srsearch": entity,
            "srlimit": 5,
            "utf8": 1,
        }

        response = self._request_with_fallback("GET", base_url, params=params)
        data = response.json()
        results = []
        for idx, item in enumerate(data.get("query", {}).get("search", []), start=1):
            title = item.get("title", "")
            results.append(
                {
                    "result_id": idx,
                    "title": title,
                    "snippet": item.get("snippet", ""),
                    "url": f"https://en.wikipedia.org/wiki/{title.replace(' ', '_')}",
                }
            )
        return results

    def search_wiki(self, entity: str) -> str:
        r"""Search the entity in WikiPedia and return the summary of the
            required page, containing factual information about
            the given entity.

        Args:
            entity (str): The entity to be searched.

        Returns:
            str: The search result. If the page corresponding to the entity
                exists, return the summary of this entity in a string.
        """
        try:
            page = self._fetch_wikipedia_page(entity)
            if page is not None and page.get("content"):
                return str(page)

            candidates = self._search_wikipedia_titles(entity)
            if candidates:
                candidate_titles = ", ".join(
                    candidate["title"] for candidate in candidates[:3]
                )
                return (
                    "No exact Wikipedia page matched the entity. "
                    f"Top candidate titles: {candidate_titles}. "
                    f"Candidate pages: {candidates}"
                )

            return (
                "There is no page in Wikipedia corresponding to entity "
                f"{entity}, please specify another word to describe the "
                "entity to be searched."
            )
        except Exception as e:
            return f"An exception occurred during the search: {e!s}"

    def search_wiki_revisions(
        self,
        entity: str,
        year: int,
        month: int
    ) -> List[Dict[str, Any]]:
        """
        Get the revisions of a Wikipedia entity in a given month, return the revision url.
        
        Args:
            entity: the name of the Wikipedia entity, e.g. "Penguin"
            year: the year, e.g. 2022
            month: the month, e.g. 12
        
        Returns:
            A list of dictionaries, each dictionary contains the timestamp, oldid and the revision url.
            If no revisions are found, an empty list is returned.
            
        Example:
            >>> revisions = get_wikipedia_revisions("Penguin", 2022, 12)
            >>> for rev in revisions:
            ...     print(rev["url"])
            https://en.wikipedia.org/w/index.php?title=Penguin&oldid=1128162556
            https://en.wikipedia.org/w/index.php?title=Penguin&oldid=1130248458
        """
        base_url = "https://en.wikipedia.org/w/api.php"
        
        # Construct the time range
        # The first day of the month
        start_date = datetime.datetime(year, month, 1)
        # The last day of the month
        last_day = calendar.monthrange(year, month)[1]
        end_date = datetime.datetime(year, month, last_day, 23, 59, 59)
        
        # Convert the time to the ISO format (UTC time, note that Wikipedia API defaults to UTC)
        start_iso = start_date.strftime("%Y-%m-%dT%H:%M:%SZ")
        end_iso = end_date.strftime("%Y-%m-%dT%H:%M:%SZ")
        
        # API parameters configuration:
        # - rvstart: start from the first day of the month
        # - rvend: end at the last day of the month
        # - rvdir: sort by time in ascending order (old -> new)
        params = {
            "action": "query",
            "format": "json",
            "titles": entity,
            "prop": "revisions",
            "rvlimit": "max",
            "rvstart": start_iso,
            "rvend": end_iso,
            "rvdir": "newer"
        }
        
        revisions_list: List[Dict[str, Any]] = []
        params["formatversion"] = 2
        params["rvprop"] = "ids|timestamp|comment|user"
        params["rvlimit"] = 500
        params["redirects"] = 1

        continue_token: Optional[Dict[str, Any]] = None

        try:
            while True:
                merged_params = dict(params)
                if continue_token:
                    merged_params.update(continue_token)

                response = self._request_with_fallback(
                    "GET",
                    base_url,
                    params=merged_params,
                )
                data = response.json()
                pages = data.get("query", {}).get("pages", [])
                if not pages:
                    break

                page = pages[0]
                title = page.get("title") or entity
                for rev in page.get("revisions", []):
                    oldid = rev.get("revid")
                    if oldid is None:
                        continue
                    revisions_list.append(
                        {
                            "timestamp": rev.get("timestamp"),
                            "oldid": oldid,
                            "user": rev.get("user"),
                            "comment": rev.get("comment", ""),
                            "url": (
                                "https://en.wikipedia.org/w/index.php"
                                f"?title={title.replace(' ', '_')}&oldid={oldid}"
                            ),
                        }
                    )

                continue_token = data.get("continue")
                if not continue_token:
                    break
        except Exception as e:
            logger.warning(f"Error in search_wiki_revisions: {e}")
            return []

        return revisions_list
    

    @dependencies_required("linkup")
    @api_keys_required(
        [
            (None, "LINKUP_API_KEY"),
        ]
    )
    def search_linkup(
        self,
        query: str,
        depth: Literal["standard", "deep"] = "standard",
        output_type: Literal[
            "searchResults", "sourcedAnswer", "structured"
        ] = "searchResults",
        structured_output_schema: Optional[str] = None,
    ) -> Dict[str, Any]:
        r"""Search for a query in the Linkup API and return results in various
        formats.

        Args:
            query (str): The search query.
            depth (Literal["standard", "deep"]): The depth of the search.
                "standard" for a straightforward search, "deep" for a more
                comprehensive search.
            output_type (Literal["searchResults", "sourcedAnswer",
                "structured"]): The type of output:
                - "searchResults" for raw search results,
                - "sourcedAnswer" for an answer with supporting sources,
                - "structured" for output based on a provided schema.
            structured_output_schema (Optional[str]): If `output_type` is
                "structured", specify the schema of the output. Must be a
                string representing a valid object JSON schema.

        Returns:
            Dict[str, Any]: A dictionary representing the search result. The
                structure depends on the `output_type`. If an error occurs,
                returns an error message.
        """
        try:
            from linkup import LinkupClient

            # Initialize the Linkup client with the API key
            LINKUP_API_KEY = os.getenv("LINKUP_API_KEY")
            client = LinkupClient(api_key=LINKUP_API_KEY)

            # Perform the search using the specified output_type
            response = client.search(
                query=query,
                depth=depth,
                output_type=output_type,
                structured_output_schema=structured_output_schema,
            )

            if output_type == "searchResults":
                results = [
                    item.__dict__
                    for item in response.__dict__.get('results', [])
                ]
                return {"results": results}

            elif output_type == "sourcedAnswer":
                answer = response.__dict__.get('answer', '')
                sources = [
                    item.__dict__
                    for item in response.__dict__.get('sources', [])
                ]
                return {"answer": answer, "sources": sources}

            elif output_type == "structured" and structured_output_schema:
                return response.__dict__

            else:
                return {"error": f"Invalid output_type: {output_type}"}

        except Exception as e:
            return {"error": f"An unexpected error occurred: {e!s}"}

    @dependencies_required("ddgs")
    def search_duckduckgo(
        self, query: str, source: str = "text", max_results: int = 5
    ) -> List[Dict[str, Any]]:
        r"""Use DuckDuckGo search engine to search information for
        the given query.

        This function queries the DuckDuckGo API for related topics to
        the given search term. The results are formatted into a list of
        dictionaries, each representing a search result.

        Args:
            query (str): The query to be searched.
            source (str): The type of information to query (e.g., "text",
                "images", "videos"). Defaults to "text".
            max_results (int): Max number of results, defaults to `5`.

        Returns:
            List[Dict[str, Any]]: A list of dictionaries where each dictionary
                represents a search result.
        """
        from ddgs import DDGS

        ddgs = DDGS()
        responses: List[Dict[str, Any]] = []

        if source == "text":
            try:
                results = ddgs.text(query, max_results=max_results)
            except Exception as e:
                # Handle specific exceptions or general request exceptions
                responses.append({"error": f"duckduckgo search failed.{e}"})

            # Iterate over results found
            for i, result in enumerate(results, start=1):
                # Creating a response object with a similar structure
                response = {
                    "result_id": i,
                    "title": result["title"],
                    "description": result["body"],
                    "url": result["href"],
                }
                responses.append(response)

        elif source == "images":
            try:
                results = ddgs.images(query, max_results=max_results)
            except Exception as e:
                # Handle specific exceptions or general request exceptions
                responses.append({"error": f"duckduckgo search failed.{e}"})

            # Iterate over results found
            for i, result in enumerate(results, start=1):
                # Creating a response object with a similar structure
                response = {
                    "result_id": i,
                    "title": result["title"],
                    "image": result["image"],
                    "url": result["url"],
                    "source": result["source"],
                }
                responses.append(response)

        elif source == "videos":
            try:
                results = ddgs.videos(query, max_results=max_results)
            except Exception as e:
                # Handle specific exceptions or general request exceptions
                responses.append({"error": f"duckduckgo search failed.{e}"})

            # Iterate over results found
            for i, result in enumerate(results, start=1):
                # Creating a response object with a similar structure
                response = {
                    "result_id": i,
                    "title": result["title"],
                    "description": result["description"],
                    "embed_url": result["embed_url"],
                    "publisher": result["publisher"],
                    "duration": result["duration"],
                    "published": result["published"],
                }
                responses.append(response)

        # If no answer found, return an empty list
        return responses

    @api_keys_required(
        [
            (None, 'BRAVE_API_KEY'),
        ]
    )
    def search_brave(
        self,
        q: str,
        country: str = "US",
        search_lang: str = "en",
        ui_lang: str = "en-US",
        count: int = 20,
        offset: int = 0,
        safesearch: str = "moderate",
        freshness: Optional[str] = None,
        text_decorations: bool = True,
        spellcheck: bool = True,
        result_filter: Optional[str] = None,
        goggles_id: Optional[str] = None,
        units: Optional[str] = None,
        extra_snippets: Optional[bool] = None,
        summary: Optional[bool] = None,
    ) -> Dict[str, Any]:
        r"""This function queries the Brave search engine API and returns a
        dictionary, representing a search result.
        See https://api.search.brave.com/app/documentation/web-search/query
        for more details.

        Args:
            q (str): The user's search query term. Query cannot be empty.
                Maximum of 400 characters and 50 words in the query.
            country (str): The search query country where results come from.
                The country string is limited to 2 character country codes of
                supported countries. For a list of supported values, see
                Country Codes. (default: :obj:`US `)
            search_lang (str): The search language preference. The 2 or more
                character language code for which search results are provided.
                For a list of possible values, see Language Codes.
            ui_lang (str): User interface language preferred in response.
                Usually of the format '<language_code>-<country_code>'. For
                more, see RFC 9110. For a list of supported values, see UI
                Language Codes.
            count (int): The number of search results returned in response.
                The maximum is 20. The actual number delivered may be less than
                requested. Combine this parameter with offset to paginate
                search results.
            offset (int): The zero based offset that indicates number of search
                results per page (count) to skip before returning the result.
                The maximum is 9. The actual number delivered may be less than
                requested based on the query. In order to paginate results use
                this parameter together with count. For example, if your user
                interface displays 20 search results per page, set count to 20
                and offset to 0 to show the first page of results. To get
                subsequent pages, increment offset by 1 (e.g. 0, 1, 2). The
                results may overlap across multiple pages.
            safesearch (str): Filters search results for adult content.
                The following values are supported:
                - 'off': No filtering is done.
                - 'moderate': Filters explicit content, like images and videos,
                    but allows adult domains in the search results.
                - 'strict': Drops all adult content from search results.
            freshness (Optional[str]): Filters search results by when they were
                discovered:
                - 'pd': Discovered within the last 24 hours.
                - 'pw': Discovered within the last 7 Days.
                - 'pm': Discovered within the last 31 Days.
                - 'py': Discovered within the last 365 Days.
                - 'YYYY-MM-DDtoYYYY-MM-DD': Timeframe is also supported by
                    specifying the date range e.g. '2022-04-01to2022-07-30'.
            text_decorations (bool): Whether display strings (e.g. result
                snippets) should include decoration markers (e.g. highlighting
                characters).
            spellcheck (bool): Whether to spellcheck provided query. If the
                spellchecker is enabled, the modified query is always used for
                search. The modified query can be found in altered key from the
                query response model.
            result_filter (Optional[str]): A comma delimited string of result
                types to include in the search response. Not specifying this
                parameter will return back all result types in search response
                where data is available and a plan with the corresponding
                option is subscribed. The response always includes query and
                type to identify any query modifications and response type
                respectively. Available result filter values are:
                - 'discussions'
                - 'faq'
                - 'infobox'
                - 'news'
                - 'query'
                - 'summarizer'
                - 'videos'
                - 'web'
                - 'locations'
            goggles_id (Optional[str]): Goggles act as a custom re-ranking on
                top of Brave's search index. For more details, refer to the
                Goggles repository.
            units (Optional[str]): The measurement units. If not provided,
                units are derived from search country. Possible values are:
                - 'metric': The standardized measurement system
                - 'imperial': The British Imperial system of units.
            extra_snippets (Optional[bool]): A snippet is an excerpt from a
                page you get as a result of the query, and extra_snippets
                allow you to get up to 5 additional, alternative excerpts. Only
                available under Free AI, Base AI, Pro AI, Base Data, Pro Data
                and Custom plans.
            summary (Optional[bool]): This parameter enables summary key
                generation in web search results. This is required for
                summarizer to be enabled.

        Returns:
            Dict[str, Any]: A dictionary representing a search result.
        """

        import requests

        BRAVE_API_KEY = os.getenv("BRAVE_API_KEY")

        url = "https://api.search.brave.com/res/v1/web/search"
        headers = {
            "Content-Type": "application/json",
            "X-BCP-APIV": "1.0",
            "X-Subscription-Token": BRAVE_API_KEY,
        }

        ParamsType: TypeAlias = Dict[
            str,
            Union[str, int, float, List[Union[str, int, float]], None],
        ]

        params: ParamsType = {
            "q": q,
            "country": country,
            "search_lang": search_lang,
            "ui_lang": ui_lang,
            "count": count,
            "offset": offset,
            "safesearch": safesearch,
            "freshness": freshness,
            "text_decorations": text_decorations,
            "spellcheck": spellcheck,
            "result_filter": result_filter,
            "goggles_id": goggles_id,
            "units": units,
            "extra_snippets": extra_snippets,
            "summary": summary,
        }

        response = requests.get(url, headers=headers, params=params, timeout=20)
        response.raise_for_status()
        data = response.json().get("web", {})
        return data

    @api_keys_required(
        [
            (None, 'GOOGLE_API_KEY'),
            (None, 'SEARCH_ENGINE_ID'),
        ]
    )
    def search_google(
        self, query: str, num_result_pages: int = 5
    ) -> List[Dict[str, Any]]:
        r"""Use Google search engine to search information for the given query.

        Args:
            query (str): The query to be searched.
            num_result_pages (int): The number of result pages to retrieve.

        Returns:
            List[Dict[str, Any]]: A list of dictionaries where each dictionary
            represents a website.
                Each dictionary contains the following keys:
                - 'result_id': A number in order.
                - 'title': The title of the website.
                - 'description': A brief description of the website.
                - 'long_description': More detail of the website.
                - 'url': The URL of the website.

                Example:
                {
                    'result_id': 1,
                    'title': 'OpenAI',
                    'description': 'An organization focused on ensuring that
                    artificial general intelligence benefits all of humanity.',
                    'long_description': 'OpenAI is a non-profit artificial
                    intelligence research company. Our goal is to advance
                    digital intelligence in the way that is most likely to
                    benefit humanity as a whole',
                    'url': 'https://www.openai.com'
                }
            title, description, url of a website.
        """
        import requests

        # https://developers.google.com/custom-search/v1/overview
        GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")
        # https://cse.google.com/cse/all
        SEARCH_ENGINE_ID = os.getenv("SEARCH_ENGINE_ID")

        # Using the first page
        start_page_idx = 1
        # Different language may get different result
        search_language = "en"
        # How many pages to return
        num_result_pages = num_result_pages
        # Constructing the URL
        # Doc: https://developers.google.com/custom-search/v1/using_rest
        url = (
            f"https://www.googleapis.com/customsearch/v1?"
            f"key={GOOGLE_API_KEY}&cx={SEARCH_ENGINE_ID}&q={query}&start="
            f"{start_page_idx}&lr={search_language}&num={num_result_pages}"
        )

        responses = []
        # Fetch the results given the URL
        try:
            # Make the get
            result = requests.get(url)
            data = result.json()

            # Get the result items
            if "items" in data:
                search_items = data.get("items")

                # Iterate over 10 results found
                for i, search_item in enumerate(search_items, start=1):
                    # Check metatags are present
                    if "pagemap" not in search_item:
                        continue
                    if "metatags" not in search_item["pagemap"]:
                        continue
                    if (
                        "og:description"
                        in search_item["pagemap"]["metatags"][0]
                    ):
                        long_description = search_item["pagemap"]["metatags"][
                            0
                        ]["og:description"]
                    else:
                        long_description = "N/A"
                    # Get the page title
                    title = search_item.get("title")
                    # Page snippet
                    snippet = search_item.get("snippet")

                    # Extract the page url
                    link = search_item.get("link")
                    response = {
                        "result_id": i,
                        "title": title,
                        "description": snippet,
                        "long_description": long_description,
                        "url": link,
                    }
                    responses.append(response)
            else:
                responses.append({"error": "google search failed."})

        except requests.RequestException:
            # Handle specific exceptions or general request exceptions
            responses.append({"error": "google search failed."})
        # If no answer found, return an empty list
        return responses
    

    @dependencies_required("wolframalpha")
    def query_wolfram_alpha(
        self, query: str, is_detailed: bool = False
    ) -> Union[str, Dict[str, Any]]:
        r"""Queries Wolfram|Alpha and returns the result. Wolfram|Alpha is an
        answer engine developed by Wolfram Research. It is offered as an online
        service that answers factual queries by computing answers from
        externally sourced data.

        Args:
            query (str): The query to send to Wolfram Alpha.
            is_detailed (bool): Whether to include additional details
                including step by step information in the result.
                (default: :obj:`False`)

        Returns:
            Union[str, Dict[str, Any]]: The result from Wolfram Alpha.
                Returns a string if `is_detailed` is False, otherwise returns
                a dictionary with detailed information.
        """
        import wolframalpha

        WOLFRAMALPHA_APP_ID = os.environ.get("WOLFRAMALPHA_APP_ID")
        if not WOLFRAMALPHA_APP_ID:
            raise ValueError(
                "`WOLFRAMALPHA_APP_ID` not found in environment "
                "variables. Get `WOLFRAMALPHA_APP_ID` here: `https://products.wolframalpha.com/api/`."
            )

        try:
            client = wolframalpha.Client(WOLFRAMALPHA_APP_ID)
            res = client.query(query)

        except Exception as e:
            return f"Wolfram Alpha wasn't able to answer it. Error: {e}"

        pased_result = self._parse_wolfram_result(res)

        if is_detailed:
            step_info = self._get_wolframalpha_step_by_step_solution(
                WOLFRAMALPHA_APP_ID, query
            )
            pased_result["steps"] = step_info
            return pased_result

        return pased_result["final_answer"]

    def _parse_wolfram_result(self, result) -> Dict[str, Any]:
        r"""Parses a Wolfram Alpha API result into a structured dictionary
        format.

        Args:
            result: The API result returned from a Wolfram Alpha
                query, structured with multiple pods, each containing specific
                information related to the query.

        Returns:
            dict: A structured dictionary with the original query and the
                final answer.
        """

        # Extract the original query
        query = result.get("@inputstring", "")

        # Initialize a dictionary to hold structured output
        output = {"query": query, "pod_info": [], "final_answer": None}

        # Loop through each pod to extract the details
        for pod in result.get("pod", []):
            # Handle the case where subpod might be a list
            subpod_data = pod.get("subpod", {})
            if isinstance(subpod_data, list):
                # If it's a list, get the first item for 'plaintext' and 'img'
                description, image_url = next(
                    (
                        (data["plaintext"], data["img"])
                        for data in subpod_data
                        if "plaintext" in data and "img" in data
                    ),
                    ("", ""),
                )
            else:
                # Otherwise, handle it as a dictionary
                description = subpod_data.get("plaintext", "")
                image_url = subpod_data.get("img", {}).get("@src", "")

            pod_info = {
                "title": pod.get("@title", ""),
                "description": description,
                "image_url": image_url,
            }

            # For Results pod, collect all plaintext values from subpods
            if pod.get("@title") == "Results":
                results_text = []
                if isinstance(subpod_data, list):
                    for subpod in subpod_data:
                        if subpod.get("plaintext"):
                            results_text.append(subpod["plaintext"])
                else:
                    if description:
                        results_text.append(description)
                pod_info["description"] = "\n".join(results_text)

            # Add to steps list
            output["pod_info"].append(pod_info)

            # Get final answer
            if pod.get("@primary", False):
                output["final_answer"] = description

        return output

    def _get_wolframalpha_step_by_step_solution(
        self, app_id: str, query: str
    ) -> dict:
        r"""Retrieve a step-by-step solution from the Wolfram Alpha API for a
        given query.

        Args:
            app_id (str): Your Wolfram Alpha API application ID.
            query (str): The mathematical or computational query to solve.

        Returns:
            dict: The step-by-step solution response text from the Wolfram
                Alpha API.
        """
        # Define the base URL
        url = "https://api.wolframalpha.com/v2/query"

        # Set up the query parameters
        params = {
            "appid": app_id,
            "input": query,
            "podstate": ["Result__Step-by-step solution", "Show all steps"],
            "format": "plaintext",
        }

        # Send the request
        response = requests.get(url, params=params)
        root = ET.fromstring(response.text)

        # Extracting step-by-step steps, including 'SBSStep' and 'SBSHintStep'
        steps = []
        # Find all subpods within the 'Results' pod
        for subpod in root.findall(".//pod[@title='Results']//subpod"):
            # Check if the subpod has the desired stepbystepcontenttype
            content_type = subpod.find("stepbystepcontenttype")
            if content_type is not None and content_type.text in [
                "SBSStep",
                "SBSHintStep",
            ]:
                plaintext = subpod.find("plaintext")
                if plaintext is not None and plaintext.text:
                    step_text = plaintext.text.strip()
                    cleaned_step = step_text.replace(
                        "Hint: |", ""
                    ).strip()  # Remove 'Hint: |' if present
                    steps.append(cleaned_step)

        # Structuring the steps into a dictionary
        structured_steps = {}
        for i, step in enumerate(steps, start=1):
            structured_steps[f"step{i}"] = step

        return structured_steps

    def tavily_search(
        self, query: str, num_results: int = 5, **kwargs
    ) -> List[Dict[str, Any]]:
        r"""Use Tavily Search API to search information for the given query.

        Args:
            query (str): The query to be searched.
            num_results (int): The number of search results to retrieve
                (default is `5`).
            **kwargs: Additional optional parameters supported by Tavily's API:
                - search_depth (str): "basic" or "advanced" search depth.
                - topic (str): The search category, e.g., "general" or "news."
                - days (int): Time frame in days for news-related searches.
                - max_results (int): Max number of results to return
                  (overrides `num_results`).
                See https://docs.tavily.com/docs/python-sdk/tavily-search/
                api-reference for details.

        Returns:
            List[Dict[str, Any]]: A list of dictionaries representing search
                results. Each dictionary contains:
                - 'result_id' (int): The result's index.
                - 'title' (str): The title of the result.
                - 'description' (str): A brief description of the result.
                - 'long_description' (str): Detailed information, if available.
                - 'url' (str): The URL of the result.
                - 'content' (str): Relevant content from the search result.
                - 'images' (list): A list of related images (if
                  `include_images` is True).
                - 'published_date' (str): Publication date for news topics
                  (if available).
        """
        from tavily import TavilyClient  # type: ignore[import-untyped]

        Tavily_API_KEY = os.getenv("TAVILY_API_KEY")
        if not Tavily_API_KEY:
            raise ValueError(
                "`TAVILY_API_KEY` not found in environment variables. "
                "Get `TAVILY_API_KEY` here: `https://www.tavily.com/api/`."
            )

        client = TavilyClient(Tavily_API_KEY)

        try:
            results = client.search(query, max_results=num_results, **kwargs)
            return results
        except Exception as e:
            return [{"error": f"An unexpected error occurred: {e!s}"}]

    @api_keys_required([(None, 'BOCHA_API_KEY')])
    def search_bocha(
        self,
        query: str,
        freshness: str = "noLimit",
        summary: bool = False,
        count: int = 10,
        page: int = 1,
    ) -> Dict[str, Any]:
        r"""Query the Bocha AI search API and return search results.

        Args:
            query (str): The search query.
            freshness (str): Time frame filter for search results. Default
                is "noLimit". Options include:
                - 'noLimit': no limit (default).
                - 'oneDay': past day.
                - 'oneWeek': past week.
                - 'oneMonth': past month.
                - 'oneYear': past year.
            summary (bool): Whether to include text summaries in results.
                Default is False.
            count (int): Number of results to return (1-50). Default is 10.
            page (int): Page number of results. Default is 1.

        Returns:
            Dict[str, Any]: A dictionary containing search results, including
                web pages, images, and videos if available. The structure
                follows the Bocha AI search API response format.
        """
        import json

        BOCHA_API_KEY = os.getenv("BOCHA_API_KEY")

        url = "https://api.bochaai.com/v1/web-search"
        headers = {
            "Authorization": f"Bearer {BOCHA_API_KEY}",
            "Content-Type": "application/json",
        }

        payload = json.dumps(
            {
                "query": query,
                "freshness": freshness,
                "summary": summary,
                "count": count,
                "page": page,
            }
        )
        try:
            response = requests.post(url, headers=headers, data=payload)
            if response.status_code != 200:
                return {
                    "error": (
                        f"Bocha API failed with {response.status_code}: "
                        f"{response.text}"
                    )
                }
            return response.json()["data"]
        except requests.exceptions.RequestException as e:
            return {"error": f"Bocha AI search failed: {e!s}"}

    def search_baidu(self, query: str, max_results: int = 5) -> Dict[str, Any]:
        r"""Search Baidu using web scraping to retrieve relevant search
        results. This method queries Baidu's search engine and extracts search
        results including titles, descriptions, and URLs.

        Args:
            query (str): Search query string to submit to Baidu.
            max_results (int): Maximum number of results to return.
                (default: :obj:`5`)

        Returns:
            Dict[str, Any]: A dictionary containing search results or error
                message.
        """
        from bs4 import BeautifulSoup

        try:
            url = "https://www.baidu.com/s"
            headers = {
                "User-Agent": (
                    "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
                    "AppleWebKit/537.36 (KHTML, like Gecko) "
                    "Chrome/120.0.0.0 Safari/537.36"
                ),
                "Referer": "https://www.baidu.com",
            }
            params = {"wd": query, "rn": str(max_results)}

            response = requests.get(url, headers=headers, params=params)
            response.encoding = "utf-8"

            soup = BeautifulSoup(response.text, "html.parser")

            results = []
            for idx, item in enumerate(soup.select(".result"), 1):
                title_element = item.select_one("h3 > a")
                title = (
                    title_element.get_text(strip=True) if title_element else ""
                )

                link = title_element["href"] if title_element else ""

                desc_element = item.select_one(".c-abstract, .c-span-last")
                desc = (
                    desc_element.get_text(strip=True) if desc_element else ""
                )

                results.append(
                    {
                        "result_id": idx,
                        "title": title,
                        "description": desc,
                        "url": link,
                    }
                )
                if len(results) >= max_results:
                    break

            if not results:
                print(
                    "Warning: No results found. Check "
                    "if Baidu HTML structure has changed."
                )

            return {"results": results}

        except Exception as e:
            return {"error": f"Baidu scraping error: {e!s}"}

    def _extract_duckduckgo_results(
        self, html: str, max_results: int
    ) -> List[Dict[str, Any]]:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "html.parser")
        results: List[Dict[str, Any]] = []

        selectors = [
            ".result",
            ".web-result",
            "table",
        ]
        for selector in selectors:
            for item in soup.select(selector):
                link = item.select_one("a.result__a, a.result-link, a[href]")
                if not link:
                    continue

                raw_url = link.get("href", "")
                parsed = urlparse(raw_url)
                resolved_url = parse_qs(parsed.query).get("uddg", [""])[0]
                resolved_url = unquote(resolved_url) or raw_url
                title = link.get_text(" ", strip=True)
                snippet = ""
                snippet_node = item.select_one(
                    ".result__snippet, .result-snippet, .snippet"
                )
                if snippet_node is not None:
                    snippet = snippet_node.get_text(" ", strip=True)

                if not title or not resolved_url.startswith("http"):
                    continue

                results.append(
                    {
                        "result_id": len(results) + 1,
                        "title": title,
                        "description": snippet,
                        "url": resolved_url,
                    }
                )
                if len(results) >= max_results:
                    return results

        return results

    def _extract_duckduckgo_lite_results(
        self, html: str, max_results: int
    ) -> List[Dict[str, Any]]:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "html.parser")
        rows = [
            row
            for row in soup.select("tr")
            if row.get_text(" ", strip=True)
        ]
        results: List[Dict[str, Any]] = []
        row_idx = 0
        while row_idx < len(rows) and len(results) < max_results:
            row = rows[row_idx]
            link = row.select_one("a[href]")
            if link is None:
                row_idx += 1
                continue

            raw_url = link.get("href", "")
            parsed = urlparse(raw_url)
            resolved_url = parse_qs(parsed.query).get("uddg", [""])[0]
            resolved_url = unquote(resolved_url) or raw_url
            title = link.get_text(" ", strip=True)
            resolved_host = (urlparse(resolved_url).netloc or "").lower()

            if (
                not title
                or not resolved_url.startswith("http")
                or "duckduckgo.com" in resolved_host
            ):
                row_idx += 1
                continue

            snippet = ""
            visible_url = ""
            if row_idx + 1 < len(rows):
                snippet = rows[row_idx + 1].get_text(" ", strip=True)
            if row_idx + 2 < len(rows):
                visible_url = rows[row_idx + 2].get_text(" ", strip=True)

            if visible_url.startswith("www.") or visible_url.startswith("http"):
                snippet = f"{snippet} Source: {visible_url}".strip()

            results.append(
                {
                    "result_id": len(results) + 1,
                    "title": title,
                    "description": snippet,
                    "url": resolved_url,
                }
            )
            row_idx += 3

        return results

    def _extract_bing_results(
        self, html: str, max_results: int
    ) -> List[Dict[str, Any]]:
        from bs4 import BeautifulSoup

        soup = BeautifulSoup(html, "html.parser")
        results: List[Dict[str, Any]] = []
        for item in soup.select("li.b_algo"):
            link = item.select_one("h2 a")
            if not link:
                continue

            title = link.get_text(" ", strip=True)
            url = link.get("href", "")
            snippet_node = item.select_one(".b_caption p")
            snippet = (
                snippet_node.get_text(" ", strip=True)
                if snippet_node is not None
                else ""
            )
            if not title or not url.startswith("http"):
                continue

            results.append(
                {
                    "result_id": len(results) + 1,
                    "title": title,
                    "description": snippet,
                    "url": url,
                }
            )
            if len(results) >= max_results:
                break

        return results

    def search_web_text(
        self, query: str, max_results: int = 5
    ) -> Dict[str, Any]:
        r"""Search the web without API keys using HTML search endpoints.

        The tool prefers DuckDuckGo's HTML endpoint and falls back to Bing
        HTML results if DuckDuckGo returns nothing useful.
        """

        search_attempts = [
            (
                "duckduckgo_lite",
                "https://lite.duckduckgo.com/lite/",
                {"q": query, "kl": "us-en"},
                self._extract_duckduckgo_lite_results,
            ),
            (
                "duckduckgo_html",
                "https://html.duckduckgo.com/html/",
                {"q": query, "kl": "us-en"},
                self._extract_duckduckgo_results,
            ),
            (
                "bing",
                "https://www.bing.com/search",
                {"q": query, "cc": "us", "setlang": "en-US"},
                self._extract_bing_results,
            ),
        ]

        errors: List[str] = []
        for engine, url, params, parser in search_attempts:
            try:
                response = self._request_with_fallback(
                    "GET",
                    url,
                    params=params,
                    timeout=10,
                    allow_insecure_fallback=False,
                )
                results = parser(response.text, max_results)
                if not results:
                    errors.append(f"{engine}: no results")
                    continue
                for result in results:
                    result["engine"] = engine
                return {"results": results}
            except Exception as e:
                errors.append(f"{engine}: {e!s}")

        return {"error": "; ".join(errors)}

    def search_archived_webpage(self, url: str, date: str) -> Tuple[bool, str]:
        r"""Given a url, search the wayback machine and returns the archived version of the url for a given date.

        Args:
            url (str): The url to search for.
            date (str): The date to search for. The format should be YYYYMMDD.
        Returns:
            Tuple[bool, str]: A tuple containing a boolean indicating whether the archived version was found and the information to be returned.
        """
        logger.debug(f"Calling search_archived_webpage with url {url} and date {date}")
        try:
            normalized_date = "".join(ch for ch in date if ch.isdigit()) or date
            no_timestamp_url = "https://archive.org/wayback/available"

            response = self._request_with_fallback(
                "GET",
                no_timestamp_url,
                params={"url": url, "timestamp": normalized_date},
                timeout=8,
            ).json()
            response_notimestamp = self._request_with_fallback(
                "GET",
                no_timestamp_url,
                params={"url": url},
                timeout=8,
            ).json()

            if (
                "archived_snapshots" in response
                and "closest" in response["archived_snapshots"]
            ):
                closest = response["archived_snapshots"]["closest"]
            elif (
                "archived_snapshots" in response_notimestamp
                and "closest" in response_notimestamp["archived_snapshots"]
            ):
                closest = response_notimestamp["archived_snapshots"]["closest"]
            else:
                cdx_response = self._request_with_fallback(
                    "GET",
                    "https://web.archive.org/cdx/search/cdx",
                    params={
                        "url": url,
                        "from": normalized_date[:4],
                        "to": normalized_date[:4],
                        "output": "json",
                        "fl": "timestamp,original,statuscode",
                        "filter": "statuscode:200",
                        "limit": 1,
                    },
                    timeout=8,
                ).json()
                if len(cdx_response) > 1 and len(cdx_response[1]) >= 2:
                    timestamp = cdx_response[1][0]
                    target_url = f"https://web.archive.org/web/{timestamp}/{url}"
                    return (
                        True,
                        f"The archived version of the url {url} is {target_url} (timestamp={timestamp}).",
                    )
                return False, f"The url {url} was not archived on Wayback Machine, please try a different url."

            target_url = closest["url"]
            timestamp = closest.get("timestamp", normalized_date)
            return (
                True,
                f"The archived version of the url {url} is {target_url} (timestamp={timestamp}).",
            )
        except Exception as e:
            logger.warning(f"Error in search_archived_webpage: {e}")
            return False, f"An unexpected error occurred: {e!s}"


    def web_search(self, question: str) -> str:
        r"""Performs web search about the given query, and return the search result, containing relevant urls and results.
        If searching result does not include relevant information, you need to try other ways to solve the task instead of calling this tool again and again.
        
        Args:
            question (str): The questions which wanting to obtain relevant information through online searches.
        
        Returns:
            The search result containing url and necessary information.
        """
        model = ModelFactory.create(
            model_platform=ModelPlatformType.OPENAI,
            model_type=ModelType.GPT_4O,
        )

        search_agent = ChatAgent(
            "You are a helpful search agent.",
            model=model,
            tools=[FunctionTool(self.search_web_text),
                   FunctionTool(self.search_wiki),
                   FunctionTool(self.search_wiki_revisions),
                   FunctionTool(self.search_google),
                   FunctionTool(self.search_archived_webpage),
                   # FunctionTool(self.search_duckduckgo)
                   ]
        )

        prompt = f"""
Please act as a search agent, constructing appropriate keywords and search terms, using search toolkit to collect relevant information, including urls, webpage snapshots, etc.
Here are some tips that help you perform web search:
- Never add too many keywords in your search query! Some detailed results need to perform browser interaction to get, not using search toolkit.
- If the question is complex, search results typically do not provide precise answers. It is not likely to find the answer directly using search toolkit only, the search query should be concise and focuses on finding official sources rather than direct answers.
  For example, as for the question "What is the maximum length in meters of #9 in the first National Geographic short on YouTube that was ever released according to the Monterey Bay Aquarium website?", your first search term must be coarse-grained like "National Geographic YouTube" to find the youtube website first, and then try other fine-grained search terms step-by-step to find more urls.
- The results you return do not have to directly answer the original question, you only need to collect relevant information.
- Use general web search first to surface candidate URLs, then use Wikipedia or archive-specific tools only when the task is entity-centric or explicitly historical.  

Here are the question: {question}

Please perform web search and return the listed search result, including urls and necessary webpage snapshots, introductions, etc.
Your output should be like the followings (2-5 relevant pages from coarse-grained to fine-grained):
[
    {{
        "url": [URL],
        "information": [INFORMATION OR CONTENT]
    }},
    ...
]
"""
        resp = search_agent.step(prompt)
        search_result = resp.msgs[0].content
        logger.debug(f"Response from search agent: {search_result}")

        return search_result
        

    def get_tools(self) -> List[FunctionTool]:
        r"""Returns a list of FunctionTool objects representing the
        functions in the toolkit.

        Returns:
            List[FunctionTool]: A list of FunctionTool objects
                representing the functions in the toolkit.
        """
        return [
            FunctionTool(self.search_web_text),
            FunctionTool(self.search_wiki),
            FunctionTool(self.search_wiki_revisions),
            FunctionTool(self.search_linkup),
            FunctionTool(self.search_google),
            FunctionTool(self.query_wolfram_alpha),
            FunctionTool(self.tavily_search),
            FunctionTool(self.search_brave),
            FunctionTool(self.search_bocha),
            FunctionTool(self.search_baidu),
            FunctionTool(self.web_search),
        ]
