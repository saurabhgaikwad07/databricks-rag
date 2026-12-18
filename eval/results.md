# Eval Results

## Summary

| Mode | Hit Rate | Faithfulness | Refusal Acc | Median Latency |
|------|----------|--------------|-------------|----------------|
| dense | 80.0% | 93.8% | 75.0% | 6.7s |
| hybrid | 80.0% | 87.5% | 75.0% | 5.6s |

## Worst failures — dense

**q12** What trigger types does Structured Streaming support?
- Cause: faithfulness: The answer includes a claim about a "Real-time mode" that is not supported by the provided source chunks.
- Answer: Structured Streaming supports the following trigger types:

1. **Unspecified (Default)**: This mode starts each micro-batch as soon as the previous one finishes, with latency depending on the duration

**q17** What is the price of Snowflake credits?
- Cause: retrieval miss
- Answer: I couldn't find this in the Databricks pages I've indexed.

The closest pages I have are:
- Configure Structured Streaming trigger intervals
- What are Delta Live Tables?

**q18** How do I configure a dbt Core project?
- Cause: retrieval miss
- Answer: I couldn't find this in the Databricks pages I've indexed.

The closest pages I have are:
- Databricks integrations overview
- Configure Delta Live Tables pipeline settings


## Worst failures — hybrid

**q12** What trigger types does Structured Streaming support?
- Cause: faithfulness: The answer includes "Available Now" and "Real-time mode" as trigger types, but the provided chunks do not support these claims.
- Answer: Structured Streaming supports the following trigger types:

1. **Unspecified (Default)**: General-purpose streaming with no specific interval, starting each micro-batch as soon as the previous one fin

**q15** How do I build a CDC pipeline in Delta Live Tables?
- Cause: faithfulness: The answer includes a claim about utilizing `AUTO CDC APIs` that is not fully supported by the provided source chunks, which state that these APIs do not support Apache Spark Declarative Pipelines.
- Answer: To build a Change Data Capture (CDC) pipeline in Delta Live Tables, you can utilize the `AUTO CDC FROM SNAPSHOT` feature. Here are the steps to follow:

1. **Create a Streaming Table**: Use the `AUTO 

**q17** What is the price of Snowflake credits?
- Cause: retrieval miss
- Answer: I couldn't find this in the Databricks pages I've indexed.

The closest pages I have are:
- Configure Structured Streaming trigger intervals
- Lakehouse Monitoring overview

