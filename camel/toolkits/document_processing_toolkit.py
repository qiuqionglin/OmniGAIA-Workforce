from camel.loaders.chunkr_reader import ChunkrReader
from camel.toolkits.base import BaseToolkit
from camel.toolkits.function_tool import FunctionTool
from camel.messages import BaseMessage
from camel.models import ModelFactory, BaseModelBackend
from camel.types import ModelType, ModelPlatformType
from camel.models import OpenAIModel, DeepSeekModel
from camel.agents import ChatAgent
from camel.utils.qwen_runtime import create_qwen_model_backend
from .audio_analysis_toolkit import AudioAnalysisToolkit
from .excel_toolkit import ExcelToolkit
from .image_analysis_toolkit import ImageAnalysisToolkit
from .video_analysis_toolkit import VideoAnalysisToolkit
from docx2markdown._docx_to_markdown import docx_to_markdown
from chunkr_ai import Chunkr
import openai
import requests
import mimetypes
import json
from retry import retry
from typing import List, Dict, Any, Optional, Tuple, Literal
from PIL import Image
from io import BytesIO
from loguru import logger
from bs4 import BeautifulSoup
import asyncio
from urllib.parse import urlparse, urljoin
import os
import subprocess
import xmltodict
import asyncio
import nest_asyncio
nest_asyncio.apply()


SEARCH_RESULT_HOSTS = {
    "www.google.com",
    "google.com",
    "www.bing.com",
    "bing.com",
    "duckduckgo.com",
    "www.duckduckgo.com",
    "search.brave.com",
    "brave.com",
}


class DocumentProcessingToolkit(BaseToolkit):
    r"""A class representing a toolkit for processing document and return the content of the document.

    This class provides method for processing docx, pdf, pptx, etc. It cannot process excel files.
    """
    def __init__(
        self,
        cache_dir: Optional[str] = None,
        image_analysis_model: Optional[BaseModelBackend] = None,
        audio_analysis_model: Optional[BaseModelBackend] = None,
        video_analysis_model: Optional[BaseModelBackend] = None,
        text_processing_model: Optional[BaseModelBackend] = None,
        qwen_model_name: Optional[str] = None,
        qwen_api_base_url: Optional[str] = None,
        qwen_api_key: Optional[str] = None,
        port: Optional[int] = None,
        host: str = "localhost",
        timeout: Optional[float] = None,
        max_tokens: int = 4096,
    ):
        self.image_tool = ImageAnalysisToolkit(model=image_analysis_model)
        self.audio_tool = AudioAnalysisToolkit(
            audio_reasoning_model=audio_analysis_model,
            qwen_model_name=qwen_model_name,
            qwen_api_base_url=qwen_api_base_url,
            qwen_api_key=qwen_api_key,
            port=port,
            host=host,
            timeout=timeout,
        )
        self.video_tool = VideoAnalysisToolkit(
            download_directory=os.path.join(cache_dir or "tmp", "video"),
            model=video_analysis_model,
            qwen_model_name=qwen_model_name,
            qwen_api_base_url=qwen_api_base_url,
            qwen_api_key=qwen_api_key,
            port=port,
            host=host,
            timeout=timeout,
        )
        self.excel_tool = ExcelToolkit()
        
        self.headers = {
            "User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64) AppleWebKit/537.36 (KHTML, like Gecko) Chrome/119.0.0.0 Safari/537.36",
        }
        self.text_processing_model = text_processing_model

        self.cache_dir = "tmp/"
        if cache_dir:
            self.cache_dir = cache_dir
        
        if self.text_processing_model is None:
            self.text_processing_model = create_qwen_model_backend(
                model_name=qwen_model_name,
                api_base_url=qwen_api_base_url,
                api_key=qwen_api_key,
                port=port,
                host=host,
                timeout=timeout,
                model_config_dict={"temperature": 0.0, "max_tokens": max_tokens},
            )
    
    @retry((requests.RequestException))
    def extract_document_content(self, document_path: str, query: str = None) -> Tuple[bool, str]:
        r"""Extract the content of a given document (or url) and return the processed text.
        It may filter out some information, resulting in inaccurate content.

        Args:
            document_path (str): The path of the document to be processed, either a local path or a URL. It can process image, audio files, zip files and webpages, etc.
            query (str): The query to be used for retrieving the content. If the content is too long, the query will be used to identify which part contains the relevant information (like RAG). The query should be consistent with the current task.

        Returns:
            Tuple[bool, str]: A tuple containing a boolean indicating whether the document was processed successfully, and the content of the document (if success).
        """
        logger.debug(f"Calling extract_document_content function with document_path=`{document_path}`")

        if self._is_search_result_url(document_path):
            return (
                False,
                "Search engine result pages are not document inputs. Use the Web Research Agent "
                "or web_search_evidence to search, then pass a concrete source URL or local file here.",
            )

        if any(document_path.endswith(ext) for ext in ['.jpg', '.jpeg', '.png']):
            res = self.image_tool.ask_question_about_image(document_path, "Please make a detailed caption about the image.")
            return True, res
        
        if any(document_path.endswith(ext) for ext in ['.mp3', '.wav', '.flac', '.m4a']):
            res = self.audio_tool.ask_question_about_audio(document_path, "Please transcribe the audio content to text.")
            return True, res

        if any(document_path.endswith(ext) for ext in ['.mp4', '.mkv', '.avi', '.webm']):
            res = self.video_tool.ask_question_about_video(
                document_path,
                "Please provide a detailed summary of the video's key visual events, on-screen text, and any spoken content you can infer.",
            )
            return True, res
        
        if any(document_path.endswith(ext) for ext in ['txt']):
            with open(document_path, 'r', encoding='utf-8') as f:
                content = f.read()
            f.close()
            res = self._post_process_result(content, query)
            return True, res
        
        if any(document_path.endswith(ext) for ext in ['xls', 'xlsx']):
            res = self.excel_tool.extract_excel_content(document_path)
            return True, res

        if any(document_path.endswith(ext) for ext in ['zip']): 
            extracted_files = self._unzip_file(document_path)
            return True, f"The extracted files are: {extracted_files}"

        if any(document_path.endswith(ext) for ext in ['json', 'jsonl', 'jsonld']):
            with open(document_path, 'r', encoding='utf-8') as f:
                content = json.load(f)
            f.close()
            return True, content
        
        if any(document_path.endswith(ext) for ext in ['py']):
            with open(document_path, 'r', encoding='utf-8') as f:
                content = f.read()
            f.close()
            return True, content

        
        if any(document_path.endswith(ext) for ext in ['xml']):
            data = None
            with open(document_path, 'r', encoding='utf-8') as f:
                content = f.read()
            f.close()

            try:
                data = xmltodict.parse(content)
                logger.debug(f"The extracted xml data is: {data}")
                return True, data
            
            except Exception as e:
                logger.debug(f"The raw xml data is: {content}")
                return True, content


        if self._is_webpage(document_path):
            
            extracted_text = self._extract_webpage_content(document_path)      
            result_filtered = self._post_process_result(extracted_text, query)
            return True, result_filtered
        

        else:
            # judge if url
            parsed_url = urlparse(document_path)
            is_url = all([parsed_url.scheme, parsed_url.netloc])
            if not is_url:
                if not os.path.exists(document_path):
                    return f"Document not found at path: {document_path}."

            # if is docx file, use docx2markdown to convert it
            if document_path.endswith(".docx"):
                if is_url:
                    tmp_path = self._download_file(document_path)
                else:
                    tmp_path = document_path
                
                file_name = os.path.basename(tmp_path)
                md_file_path = f"{file_name}.md"
                docx_to_markdown(tmp_path, md_file_path)

                # load content of md file
                with open(md_file_path, "r", encoding="utf-8") as f:
                    extracted_text = f.read()
                f.close()
                return True, extracted_text
            
            if document_path.endswith(".pptx"):
                # use unstructured to extract text from pptx
                try:
                    from unstructured.partition.auto import partition
                    extracted_text = partition(document_path)
                    #return a list of text
                    extracted_text = [item.text for item in extracted_text]
                    return True, extracted_text
                except Exception as e:
                    logger.error(f"Error occurred while processing pptx: {e}")
                    return False, f"Error occurred while processing pptx: {e}"
            
            try:
                result = asyncio.run(self._extract_content_with_chunkr(document_path))
                # raise ValueError("Chunkr is not available.")
                logger.debug(f"The extracted text from chunkr is: {result}")
                result_filtered = self._post_process_result(result, query)
                return True, result_filtered

            except Exception as e:
                logger.warning(f"Error occurred while using chunkr to process document: {e}")
                if document_path.endswith(".pdf"):
                    # try using pypdf to extract text from pdf
                    try:
                        from PyPDF2 import PdfReader
                        if is_url:
                            tmp_path = self._download_file(document_path)
                            document_path = tmp_path

                        with open(document_path, 'rb') as f:
                            reader = PdfReader(f)
                            extracted_text = ""
                            for page in reader.pages:
                                extracted_text += page.extract_text()
                        
                        result_filtered = self._post_process_result(extracted_text, query)
                        return True, result_filtered

                    except Exception as e:
                        logger.error(f"Error occurred while processing pdf: {e}")
                        return False, f"Error occurred while processing pdf: {e}"
                
                # use unstructured to extract text from file
                try:
                    from unstructured.partition.auto import partition
                    extracted_text = partition(document_path)
                    #return a list of text
                    extracted_text = [item.text for item in extracted_text]
                    return True, extracted_text
                
                except Exception as e:
                    logger.error(f"Error occurred while processing document: {e}")
                    return False, f"Error occurred while processing document: {e}"
    
    
    def _post_process_result(self, result: str, query: str) -> str:
        r"""Identify whether the result is too long. If so, split it into multiple parts, and leverage a model to identify which part contains the relevant information.
        """
        import concurrent.futures
        
        def _identify_relevant_part(part_idx: int, part: str, query: str, _process_model: BaseModelBackend = None) -> Tuple[bool, str]:
            agent = ChatAgent(
                model=_process_model
            )
            
            prompt = f"""
I have retrieved some information from a long document. 
Now I have split the document into multiple parts. Your task is to identify whether the given part contains the relevant information based on the query.

If it does, return only "True". If it doesn't, return only "False". Do not return any other information.

Document part:
<document_part>
{part}
</document_part>

Query:
<query>
{query}
</query>
"""
            
            response = agent.step(prompt)
            if "true" in response.msgs[0].content.lower():
                return True, part_idx, part
            else:
                return False, part_idx, part
                
            
        max_length = 200000
        split_length = 40000
        
        if len(result) > max_length:
            # split the result into multiple parts
            logger.debug(f"The original result is too long. Splitting it into multiple parts. query: {query}")
            parts = [result[i:i+split_length] for i in range(0, len(result), split_length)]
            result_cache = {}
            # use concurrent.futures to process the parts
            with concurrent.futures.ThreadPoolExecutor(max_workers=16) as executor:
                futures = [executor.submit(_identify_relevant_part, part_idx, part, query, self.text_processing_model) for part_idx, part in enumerate(parts)]
                for future in concurrent.futures.as_completed(futures):
                    is_relevant, part_idx, part = future.result()
                    if is_relevant:
                        result_cache[part_idx] = part
            # re-assemble the parts according to the part_idx
            result_filtered = ""
            for part_idx in sorted(result_cache.keys()):
                result_filtered += result_cache[part_idx]
                result_filtered += "..."
            
            result_filtered += "(The above is the re-assembled result of the document, because the original document is too long. If empty, it means no relevant information found.)"
            if len(result_filtered) > max_length:
                result_filtered = result_filtered[:max_length]          # TODO: Refine it to be more accurate
            logger.debug(f"split context length: {len(result_filtered)}")
            return result_filtered
        
        else:
            return result

    @staticmethod
    def _is_search_result_url(url: str) -> bool:
        parsed_url = urlparse(str(url or ""))
        host = parsed_url.netloc.lower()
        path = parsed_url.path.lower()
        return host in SEARCH_RESULT_HOSTS and (
            path.startswith("/search")
            or path in {"", "/"}
            or "search" in path
        )

    def _is_webpage(self, url: str) -> bool:
        r"""Judge whether the given URL is a webpage."""
        try:
            parsed_url = urlparse(url)
            is_url = all([parsed_url.scheme, parsed_url.netloc])
            if not is_url:
                return False

            path = parsed_url.path
            file_type, _ = mimetypes.guess_type(path)
            if 'text/html' in file_type:
                return True
            
            response = requests.head(url, allow_redirects=True, timeout=10)
            content_type = response.headers.get("Content-Type", "").lower()
            
            if "text/html" in content_type:
                return True
            else:
                return False
        
        except requests.exceptions.RequestException as e:
            # raise RuntimeError(f"Error while checking the URL: {e}")
            logger.warning(f"Error while checking the URL: {e}")
            return False

        except TypeError:
            return True
    

    @retry(requests.RequestException)
    async def _extract_content_with_chunkr(self, document_path: str, output_format: Literal['json', 'markdown'] = 'markdown') -> str:
        
        chunkr = Chunkr(api_key=os.getenv("CHUNKR_API_KEY"))
        
        result = await chunkr.upload(document_path)
        
        # result = chunkr.upload(document_path)

        if result.status == "Failed":
            logger.error(f"Error while processing document {document_path}: {result.message}")
            return f"Error while processing document: {result.message}"
        
        # extract document name
        document_name = os.path.basename(document_path)
        output_file_path: str

        if output_format == 'json':
            output_file_path = f"{document_name}.json"
            result.json(output_file_path)

        elif output_format == 'markdown':
            output_file_path = f"{document_name}.md"
            result.markdown(output_file_path)

        else:
            return "Invalid output format."
        
        with open(output_file_path, "r", encoding="utf-8") as f:
            extracted_text = f.read()
        f.close()
        return extracted_text
    
    
    @retry(requests.RequestException, tries=1)
    def _extract_webpage_content_with_html2text(self, url: str) -> str:
        import html2text
        h = html2text.HTML2Text()
        response = requests.get(url, headers=self.headers, timeout=20)
        html_content = response.text
        
        h.ignore_links = False
        h.ignore_images = False
        h.ignore_tables = False
        extracted_text = h.handle(html_content)
        return extracted_text
    
    @retry(requests.RequestException, tries=1)
    def _extract_webpage_content_with_beautifulsoup(self, url: str) -> str:
        response = requests.get(url, headers=self.headers, timeout=20)
        html_content = response.text
        soup = BeautifulSoup(html_content, 'html.parser')
        extracted_text = soup.get_text()
        return extracted_text

    def _run_async_extractor(self, coroutine):
        try:
            loop = asyncio.get_event_loop()
        except RuntimeError:
            return asyncio.run(coroutine)

        if loop.is_closed():
            return asyncio.run(coroutine)
        return loop.run_until_complete(coroutine)

    def _coerce_crawl4ai_markdown(self, markdown: Any) -> str:
        if markdown is None:
            return ""
        if isinstance(markdown, str):
            return markdown

        for attr_name in ("fit_markdown", "raw_markdown", "markdown"):
            attr_value = getattr(markdown, attr_name, None)
            if attr_value:
                return str(attr_value)
        return str(markdown)

    def _extract_webpage_content_with_crawl4ai(self, url: str) -> str:
        r"""Extract a webpage through local Crawl4AI as markdown."""
        try:
            from crawl4ai import AsyncWebCrawler, BrowserConfig
        except ImportError as exc:
            raise RuntimeError("crawl4ai is not installed") from exc

        async def _crawl() -> str:
            browser_config = BrowserConfig(browser_type="chromium", headless=True)
            # crawl4ai 0.4.x forces chrome_channel="chrome" for chromium by
            # default, which requires system Chrome. Use Playwright Chromium.
            browser_config.chrome_channel = None
            async with AsyncWebCrawler(config=browser_config) as crawler:
                result = await crawler.arun(url=url)
                markdown = self._coerce_crawl4ai_markdown(
                    getattr(result, "markdown", None)
                )
                if markdown:
                    return markdown

                extracted_content = getattr(result, "extracted_content", None)
                if extracted_content:
                    return str(extracted_content)

                raise RuntimeError("crawl4ai response did not contain markdown")

        return self._run_async_extractor(_crawl())

    @retry(requests.RequestException, tries=2, delay=10, backoff=2, max_delay=60)
    def _extract_webpage_content_with_jina_reader(self, url: str) -> str:
        r"""Extract a webpage through Jina Reader as markdown.

        This follows deep-searcher's crawler contract: delegate rendering and
        cleanup to a crawler/reader backend, then pass markdown downstream.
        """
        jina_url = f"https://r.jina.ai/{url}"
        headers = {
            "X-Return-Format": "markdown",
            "X-Timeout": "30",
        }
        jina_api_token = (
            os.getenv("JINA_API_TOKEN")
            or os.getenv("JINAAI_API_KEY")
            or os.getenv("JINA_API_KEY")
        )
        if jina_api_token:
            headers["Authorization"] = f"Bearer {jina_api_token}"

        response = requests.get(jina_url, headers=headers, timeout=45)
        response.raise_for_status()
        return response.text

    def _extract_webpage_content_with_trafilatura(self, url: str) -> str:
        r"""Extract a webpage through local Trafilatura as markdown."""
        try:
            import trafilatura
        except ImportError as exc:
            raise RuntimeError("trafilatura is not installed") from exc

        downloaded = trafilatura.fetch_url(url)
        if not downloaded:
            raise RuntimeError("trafilatura failed to download webpage")

        try:
            extracted_text = trafilatura.extract(
                downloaded,
                url=url,
                output_format="markdown",
                include_links=True,
                include_images=True,
                include_tables=True,
                with_metadata=True,
            )
        except (TypeError, ValueError):
            extracted_text = trafilatura.extract(
                downloaded,
                url=url,
                include_links=True,
                include_tables=True,
                with_metadata=True,
            )

        if not extracted_text:
            raise RuntimeError("trafilatura returned no content")
        return extracted_text

    def _is_meaningful_webpage_text(self, extracted_text: Any) -> bool:
        if not isinstance(extracted_text, str):
            return False
        compact = " ".join(extracted_text.split())
        return len(compact) >= 80

    @retry(
        (requests.RequestException, RuntimeError),
        tries=1,
        delay=10,
        backoff=2,
        max_delay=60,
    )
    def _extract_webpage_content(self, url: str) -> str:
        extraction_errors: List[str] = []

        try:
            extracted_text = self._extract_webpage_content_with_crawl4ai(url)
            logger.debug(
                "The extracted markdown from Crawl4AI is: "
                f"{extracted_text[:500]}"
            )
            if self._is_meaningful_webpage_text(extracted_text):
                return extracted_text
            extraction_errors.append("crawl4ai returned insufficient content")
        except Exception as exc:
            extraction_errors.append(f"crawl4ai: {exc}")

        try:
            extracted_text = self._extract_webpage_content_with_jina_reader(url)
            logger.debug(
                "The extracted markdown from Jina Reader is: "
                f"{extracted_text[:500]}"
            )
            if self._is_meaningful_webpage_text(extracted_text):
                return extracted_text
            extraction_errors.append("jina reader returned insufficient content")
        except Exception as exc:
            extraction_errors.append(f"jina reader: {exc}")

        try:
            extracted_text = self._extract_webpage_content_with_trafilatura(url)
            logger.debug(
                "The extracted markdown from Trafilatura is: "
                f"{extracted_text[:500]}"
            )
            if self._is_meaningful_webpage_text(extracted_text):
                return extracted_text
            extraction_errors.append("trafilatura returned insufficient content")
        except Exception as exc:
            extraction_errors.append(f"trafilatura: {exc}")

        try:
            extracted_text = self._extract_webpage_content_with_html2text(url)
            logger.debug(f"The extracted text from html2text is: {extracted_text[:500]}")
            if self._is_meaningful_webpage_text(extracted_text):
                return extracted_text
            extraction_errors.append("html2text returned insufficient content")
        except Exception as exc:
            extraction_errors.append(f"html2text: {exc}")

        try:
            extracted_text = self._extract_webpage_content_with_beautifulsoup(url)
            logger.debug(
                "The extracted text from BeautifulSoup is: "
                f"{str(extracted_text)[:500]}"
            )
            if self._is_meaningful_webpage_text(extracted_text):
                return extracted_text
            extraction_errors.append("beautifulsoup returned insufficient content")
        except Exception as exc:
            extraction_errors.append(f"beautifulsoup: {exc}")

        if extraction_errors:
            raise RuntimeError(
                "Unable to extract webpage content with free extractors: "
                + "; ".join(extraction_errors)
            )
        return "No content found on the webpage."
    

    def _download_file(self, url: str):
        r"""Download a file from a URL and save it to the cache directory."""
        try:
            response = requests.get(url, stream=True, headers=self.headers)
            response.raise_for_status() 
            file_name = url.split("/")[-1]  

            file_path = os.path.join(self.cache_dir, file_name)

            with open(file_path, 'wb') as file:
                for chunk in response.iter_content(chunk_size=8192):
                    file.write(chunk)
            
            return file_path

        except requests.exceptions.RequestException as e:
            print(f"Error downloading the file: {e}")


    def _get_formatted_time(self) -> str:
        import time
        return time.strftime("%m%d%H%M")

    
    def _unzip_file(self, zip_path: str) -> List[str]:
        if not zip_path.endswith('.zip'):
            raise ValueError("Only .zip files are supported")
        
        zip_name = os.path.splitext(os.path.basename(zip_path))[0]
        extract_path = os.path.join(self.cache_dir, zip_name)
        os.makedirs(extract_path, exist_ok=True)

        try:
            subprocess.run(["unzip", "-o", zip_path, "-d", extract_path], check=True)
        except subprocess.CalledProcessError as e:
            raise RuntimeError(f"Failed to unzip file: {e}")

        extracted_files = []
        for root, _, files in os.walk(extract_path):
            for file in files:
                extracted_files.append(os.path.join(root, file))
        
        return extracted_files


    def get_tools(self) -> List[FunctionTool]:
        r"""Returns a list of FunctionTool objects representing the functions in the toolkit.

        Returns:
            List[FunctionTool]: A list of FunctionTool objects representing the functions in the toolkit.
        """
        return [
            FunctionTool(self.extract_document_content),
        ]
