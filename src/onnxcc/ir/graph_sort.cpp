#include "onnxcc/ir/graph_sort.h"

#include <functional>
#include <queue>
#include <string>
#include <utility>

#include "onnxcc/ir/graph_analysis.h"

namespace onnxcc {

Status topological_sort(const Graph& graph,std::vector<std::size_t>& order){
    ProducerConsumerMaps maps;
    Status status = build_maps(graph, maps);
    if (!status.ok()) return status;
    std::priority_queue<std::size_t, std::vector<std::size_t>, std::greater<>> store;
    std::vector<std::size_t> indegree(graph.nodes.size(),0);
    std::vector<std::size_t> sorted;
    for(const auto& tensor: maps.consumer){
        if (!maps.producer.contains(tensor.first)) continue; 
        for(const auto& node: tensor.second){
            indegree[node]++;

        }

    }
    for(std::size_t i=0;i<indegree.size();++i){
        if(indegree[i]==0)store.push(i);
    }
    while(!store.empty()){
        std::size_t node = store.top();
        store.pop();
        sorted.push_back(node);
        for(const auto& output: graph.nodes[node].outputs){
            auto it=maps.consumer.find(output);
            if(it==maps.consumer.end())continue;
            for(std::size_t next: it->second){
                indegree[next]-=1;
                if(indegree[next]==0){
                    store.push(next);
                }
            }
        }

    }
    // Nodes left over means there is a cycle
    if(sorted.size()!=graph.nodes.size()){
        // Start at any stuck node and walk back through stuck producers until one repeats
        std::size_t node=0;
        while(indegree[node]==0)++node;
        std::vector<bool> visited(graph.nodes.size(),false);
        std::vector<std::size_t> path;
        while(!visited[node]){
            visited[node]=true;
            path.push_back(node);
            for(const auto& input: graph.nodes[node].inputs){
                auto it=maps.producer.find(input);
                if(it!=maps.producer.end()&&indegree[it->second]>0){
                    node=it->second;
                    break;
                }
            }
        }
        // path is backwards, so read it from the end down to the repeated node
        std::string names="'"+graph.nodes[node].name+"'";
        for(std::size_t i=path.size();i-->0;){
            names+=" -> '"+graph.nodes[path[i]].name+"'";
            if(path[i]==node)break;
        }
        return Status::error("graph has a cycle: "+names);
    }
    order=std::move(sorted);
    return Status::ok_value();
}

}  // namespace onnxcc
