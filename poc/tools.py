"""The domain tools agents can be given. Each returns fixed demo data, so the demo behaves the same every time.

In the harness these would be MCP or REST tools behind the tool executor. Here they are plain functions, because
the POC is about how agents are modelled, not about how tools are reached.
"""

import asyncio

from langchain_core.tools import BaseTool, tool

from poc.config import Settings

_WEATHER = {
    "kochi": "Today: light rain from 3 pm to 7 pm, 28 to 31 C, wind 12 km/h. Tomorrow: dry and sunny, 30 C.",
    "kumarakom": "Today: cloudy, no rain, 29 C. Tomorrow: heavy rain all day.",
}


def build_tools(settings: Settings) -> dict[str, BaseTool]:
    """All tools, by name. The soil report waits, so the demo can register an agent while a task is still running."""

    @tool
    async def weather_forecast(place: str) -> str:
        """Today's and tomorrow's weather forecast for a town or village."""
        return _WEATHER.get(place.strip().lower(), f"{place}: dry today and tomorrow, 30 C.")

    @tool
    async def soil_report(village: str) -> str:
        """The latest soil test report for a village: pH and nutrient levels. Takes a few seconds."""
        await asyncio.sleep(settings.soil_report_delay_s)
        return (f"Soil report for {village}: pH 5.6 (acidic), nitrogen low, phosphorus medium, potassium high, "
                "organic carbon 0.4 percent.")

    @tool
    async def scheme_eligibility(land_acres: float) -> str:
        """Which farmer welfare schemes a farmer qualifies for, from the land they hold."""
        if land_acres <= 5:
            return ("Eligible for small-farmer income support (Rs 6,000 a year in three instalments) and the "
                    "subsidised seed scheme.")
        return "Eligible for the subsidised seed scheme only; income support is for farmers with 5 acres or less."

    @tool
    async def loan_eligibility(land_acres: float, crop: str) -> str:
        """The crop loan a farmer can get for a crop and an area of land."""
        limit = int(land_acres * 55_000)
        return (f"Crop loan for {crop} on {land_acres} acres: up to Rs {limit:,}, at 7 percent a year, reduced to "
                "4 percent if repaid on time.")

    @tool
    async def crop_insurance(crop: str) -> str:
        """Crop insurance cover and premium for a crop this season."""
        return (f"{crop}: sum insured Rs 40,000 per acre; the farmer pays a 2 percent premium. Enrol before the "
                "end of the sowing month.")

    @tool
    async def mandi_prices(crop: str) -> str:
        """Today's wholesale market (mandi) price for a crop."""
        return f"{crop}: Rs 2,300 per quintal at the Ernakulam market today, up 2 percent on last week."

    tools = [weather_forecast, soil_report, scheme_eligibility, loan_eligibility, crop_insurance, mandi_prices]
    return {t.name: t for t in tools}
